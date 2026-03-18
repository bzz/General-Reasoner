"""
General Reasoner RL training, refactored to use tinker_cookbook/rl/train.py.

Original script modified from:
  https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/recipes/rl_loop.py

Key differences from the original tinker_train_general_reasoner.py:
- Replaced the manual training loop with tinker_cookbook.rl.train.main(), which handles:
    - Checkpointing / resuming
    - Async rollout collection
    - KL penalty, post-KL metrics
    - Evaluators and logtree HTML logging
- Replaced raw tinker sampling with the Env / EnvGroupBuilder / RLDataset abstractions.
- GeneralVerifier now uses openai.AsyncOpenAI pointed at an external vLLM server
  (started separately with `vllm serve TIGER-Lab/general-verifier`).
  Concurrency is bounded by max_concurrent_verification (semaphore); the server's
  continuous batcher handles throughput, mirroring max_concurrent_scoring in verifiers_rl.
"""

import asyncio
import logging
import math
import re
from dataclasses import dataclass
from typing import Sequence

import chz
import datasets
import openai
import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl.train import Config, main
from tinker_cookbook.rl.types import (
    Action,
    Env,
    EnvGroupBuilder,
    Metrics,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
    Trajectory,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import logtree
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)

VERIFIER_PROMPT_TEMPLATE = (
    "User: ### Question: {question}\n\n"
    "### Ground Truth Answer: {ground_truth}\n\n"
    "### Student Answer: {student_answer}\n\n"
    "For the above question, please verify if the student's answer is equivalent to the ground truth answer.\n"
    "Do not solve the question by yourself; just check if the student's answer is equivalent to the ground truth answer.\n"
    "If the student's answer is correct, output \"Final Decision: Yes\". "
    "If the student's answer is incorrect, output \"Final Decision: No\". Assistant:"
)

VERIFIER_PASS_TAG = "Final Decision: Yes"
QUESTION_SUFFIX = " Please reason step by step, and put your final answer within \\boxed{}."


# ---------------------------------------------------------------------------
# Answer extraction helpers (unchanged from original)
# ---------------------------------------------------------------------------

def extract_last_boxed(text: str) -> str | None:
    """Extract the last occurrence of a boxed answer from the input text."""
    pattern = r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"
    matches = list(re.finditer(pattern, text))
    if matches:
        return matches[-1].group(1)
    return None


def extract_last_final_answer(text: str) -> str | None:
    """Try to extract the final answer using several candidate patterns."""
    candidate_patterns = [
        r"Final Answer:\s*((?:[^<]|<[^<])*?)\n",
        r"Final Answer is:\s*((?:[^<]|<[^<])*?)\n",
        r"The answer is:\s*((?:[^<]|<[^<])*?)\n",
        r"Answer:\s*((?:[^<]|<[^<])*?)\n",
        r"Solution:\s*((?:[^<]|<[^<])*?)\n",
        r"The solution is:\s*((?:[^<]|<[^<])*?)\n",
    ]
    last_match = None
    last_position = -1
    for pattern in candidate_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if match.start() > last_position:
                last_position = match.start()
                last_match = match.group(1).strip()

    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]
    for stop_word in stop_words:
        if last_match and last_match.endswith(stop_word):
            last_match = last_match[: -len(stop_word)].strip()

    return last_match


def extract_solution(solution_str: str) -> str | None:
    boxed = extract_last_boxed(solution_str)
    if boxed is not None:
        return boxed
    return extract_last_final_answer(solution_str)


# ---------------------------------------------------------------------------
# LLM-based verifier — uses openai.AsyncOpenAI against a vLLM server
# ---------------------------------------------------------------------------

class GeneralVerifier:
    """
    Async verifier backed by an OpenAI-compatible vLLM server.

    Start the server separately:
        vllm serve TIGER-Lab/general-verifier --port 8000

    Concurrency is controlled by the optional semaphore so the caller can cap
    in-flight requests; the server's continuous batcher handles throughput.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str,
        semaphore: asyncio.Semaphore | None = None,
    ):
        self.client = openai.AsyncOpenAI(base_url=base_url, api_key="EMPTY")
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.semaphore = semaphore

    def _truncate_response(self, response: str | None) -> str:
        if not response:
            return ""
        return self.tokenizer.decode(self.tokenizer.encode(response)[-1024:])

    async def _verify_one(self, prompt: str) -> str:
        async with self.semaphore if self.semaphore else asyncio.nullcontext():
            response = await self.client.completions.create(
                model=self.model_name,
                prompt=prompt,
                temperature=0,
                max_tokens=2048,
            )
        return response.choices[0].text.strip()

    async def verify_batch(
        self,
        questions: list[str],
        ground_truths: list[str],
        responses: list[str],
    ) -> list[float]:
        student_answers = [extract_solution(r) for r in responses]
        ground_truths_trunc = [self._truncate_response(gt) for gt in ground_truths]
        student_answers_trunc = [self._truncate_response(sa) for sa in student_answers]

        prompts = [
            VERIFIER_PROMPT_TEMPLATE.format(
                question=q,
                ground_truth=gt,
                student_answer=sa,
            )
            for q, gt, sa in zip(questions, ground_truths_trunc, student_answers_trunc)
        ]
        verifier_responses = await asyncio.gather(
            *[self._verify_one(p) for p in prompts]
        )

        rewards: list[float] = []
        for verifier_response, gt, sa in zip(
            verifier_responses, ground_truths_trunc, student_answers_trunc
        ):
            try:
                if VERIFIER_PASS_TAG in verifier_response:
                    sa_len = len(self.tokenizer.encode(sa))
                    gt_len = len(self.tokenizer.encode(gt))
                    difference = min(abs(sa_len - gt_len), 10)
                    rewards.append(1.0 - difference * 0.05)
                else:
                    rewards.append(0.0)
            except Exception as e:
                logger.warning(f"Error computing reward: {e}")
                rewards.append(0.0)
        return rewards


# ---------------------------------------------------------------------------
# RL environment
# ---------------------------------------------------------------------------

class GeneralReasonerEnv(Env):
    """
    Single-turn QA environment for WebInstruct-verified.

    The step reward is always 0; the actual reward is computed via batched
    LLM verification in GeneralReasonerGroupBuilder.compute_group_rewards().
    """

    def __init__(self, question: str, answer: str, renderer: renderers.Renderer):
        self.question = question
        self.answer = answer
        self.renderer = renderer

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        convo = [{"role": "user", "content": self.question + QUESTION_SUFFIX}]
        return self.renderer.build_generation_prompt(convo), self.renderer.get_stop_sequences()

    async def step(self, action: Action) -> StepResult:
        parsed_message, _ = self.renderer.parse_response(action)
        response = parsed_message["content"]

        logtree.log_text(f"Question: {self.question}")
        logtree.log_text(f"Response: {response}")
        logtree.log_text(f"Ground truth: {self.answer}")

        # Reward is deferred to compute_group_rewards for efficient batched verification.
        return StepResult(
            reward=0.0,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.renderer.get_stop_sequences(),
        )


@dataclass
class GeneralReasonerGroupBuilder(EnvGroupBuilder):
    """
    Builds a group of GeneralReasonerEnvs for a single (question, answer) pair
    and computes rewards via batched LLM verification after all rollouts finish.
    """

    question: str
    answer: str
    renderer: renderers.Renderer
    verifier: GeneralVerifier
    group_size: int

    async def make_envs(self) -> Sequence[Env]:
        return [
            GeneralReasonerEnv(self.question, self.answer, self.renderer)
            for _ in range(self.group_size)
        ]

    async def compute_group_rewards(
        self,
        trajectory_group: list[Trajectory],
        env_group: Sequence[Env],
    ) -> list[tuple[float, Metrics]]:
        # Decode the model response from each trajectory's action tokens.
        responses: list[str] = []
        for trajectory in trajectory_group:
            if trajectory.transitions:
                ac_tokens = trajectory.transitions[0].ac.tokens
                parsed_message, _ = self.renderer.parse_response(ac_tokens)
                responses.append(parsed_message["content"])
            else:
                responses.append("")

        questions = [self.question] * len(trajectory_group)
        answers = [self.answer] * len(trajectory_group)

        rewards = await self.verifier.verify_batch(questions, answers, responses)

        return [(r, {"verified": float(r > 0)}) for r in rewards]

    def logging_tags(self) -> list[str]:
        return ["general_reasoner", "webinstruct"]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class WebInstructDataset(RLDataset):
    """TIGER-Lab/WebInstruct-verified training dataset."""

    def __init__(
        self,
        batch_size: int,
        group_size: int,
        renderer: renderers.Renderer,
        verifier: GeneralVerifier,
    ):
        ds = datasets.load_dataset("TIGER-Lab/WebInstruct-verified")
        assert isinstance(ds, datasets.DatasetDict)
        self.ds = ds["train"]
        self.batch_size = batch_size
        self.group_size = group_size
        self.renderer = renderer
        self.verifier = verifier

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        batch_start = index * self.batch_size
        batch_end = min((index + 1) * self.batch_size, len(self.ds))
        batch_rows = self.ds.select(range(batch_start, batch_end))
        return [
            GeneralReasonerGroupBuilder(
                question=row["question"],
                answer=row["answer"],
                renderer=self.renderer,
                verifier=self.verifier,
                group_size=self.group_size,
            )
            for row in batch_rows
        ]

    def __len__(self) -> int:
        return math.ceil(len(self.ds) / self.batch_size)


@chz.chz
class WebInstructDatasetBuilder(RLDatasetBuilder):
    """Builds WebInstruct training dataset and initialises the async verifier."""

    batch_size: int
    model_name_for_tokenizer: str
    renderer_name: str
    group_size: int
    verifier_model: str = "TIGER-Lab/general-verifier"
    verifier_base_url: str = "http://localhost:8000/v1"
    max_concurrent_verification: int = -1  # -1 = unlimited

    async def __call__(self) -> tuple[WebInstructDataset, None]:
        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=tokenizer)
        # asyncio.Semaphore must be created inside a running event loop.
        semaphore = (
            asyncio.Semaphore(self.max_concurrent_verification)
            if self.max_concurrent_verification > 0
            else None
        )
        verifier = GeneralVerifier(self.verifier_model, self.verifier_base_url, semaphore)
        return (
            WebInstructDataset(
                batch_size=self.batch_size,
                group_size=self.group_size,
                renderer=renderer,
                verifier=verifier,
            ),
            None,
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

@chz.chz
class CLIConfig:
    """Command-line configuration for General Reasoner RL training."""

    # Model
    model_name: str = "Qwen/Qwen3-8B-Base"
    lora_rank: int = 32
    renderer_name: str | None = None
    load_checkpoint_path: str | None = None

    # Verifier (server must be started separately: vllm serve TIGER-Lab/general-verifier)
    verifier_model: str = "TIGER-Lab/general-verifier"
    verifier_base_url: str = "http://localhost:8000/v1"
    max_concurrent_verification: int = -1  # -1 = unlimited; mirrors max_concurrent_scoring in verifiers_rl

    # Training hyperparameters
    group_size: int = 8
    # Number of questions (groups) per batch. Each group generates group_size rollouts.
    # Matches the original batch_size=1024 default (1024 questions × 8 rollouts = 8192 total).
    groups_per_batch: int = 1024
    learning_rate: float = 4e-5
    max_tokens: int = 8192
    temperature: float = 1.0

    # Logging
    log_path: str = "./log"
    wandb_project: str | None = None
    wandb_name: str | None = None

    # Checkpointing / eval
    save_every: int = 20
    eval_every: int = 20

    # Service
    base_url: str | None = None


async def cli_main(cli_config: CLIConfig) -> None:
    renderer_name = cli_config.renderer_name or model_info.get_recommended_renderer_name(
        cli_config.model_name
    )

    config = Config(
        learning_rate=cli_config.learning_rate,
        dataset_builder=WebInstructDatasetBuilder(
            batch_size=cli_config.groups_per_batch,
            model_name_for_tokenizer=cli_config.model_name,
            renderer_name=renderer_name,
            group_size=cli_config.group_size,
            verifier_model=cli_config.verifier_model,
            verifier_base_url=cli_config.verifier_base_url,
            max_concurrent_verification=cli_config.max_concurrent_verification,
        ),
        model_name=cli_config.model_name,
        lora_rank=cli_config.lora_rank,
        max_tokens=cli_config.max_tokens,
        temperature=cli_config.temperature,
        wandb_project=cli_config.wandb_project,
        wandb_name=cli_config.wandb_name,
        log_path=cli_config.log_path,
        base_url=cli_config.base_url,
        load_checkpoint_path=cli_config.load_checkpoint_path,
        save_every=cli_config.save_every,
        eval_every=cli_config.eval_every,
        # Skip groups where all rollouts get the same reward (same as original).
        remove_constant_reward_groups=True,
    )

    await main(config)


if __name__ == "__main__":
    cli_config = chz.entrypoint(CLIConfig)
    asyncio.run(cli_main(cli_config))

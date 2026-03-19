"""
General reasoner RL training script, migrated to use tinker_cookbook/rl/train.py.

This is a refactored version of tinker_train_general_reasoner.py that uses the
structured RL training framework from tinker_cookbook.rl.train instead of a
manual training loop.

Key changes from the original:
  - Uses the Env / EnvGroupBuilder / RLDataset / RLDatasetBuilder abstractions
  - Delegates the training loop to tinker_cookbook.rl.train.main()
  - Reward computation is done via EnvGroupBuilder.compute_group_rewards()
    using a batch verifier call per group (group_size samples at a time)
  - Supports async training, streaming minibatches, evaluations, KL penalties,
    and all other features from the rl/train.py framework

Known limitations vs. the original:

  1. Verifier batching granularity.  The original collects ALL responses across
     the entire batch (batch_size * group_size samples) and makes a single
     vLLM verifier call.  In this version, compute_group_rewards() is called
     per-group inside do_group_rollout(), so the verifier is called once per
     group with only group_size samples.  With the default config (batch_size
     =1024, group_size=8) this means 1024 vLLM calls of 8 samples each
     instead of 1 call of 8192 samples -- a significant efficiency regression.
     The rl/train.py framework has no hook for batch-level reward computation
     after all group rollouts complete; compute_group_rewards() is the only
     extension point and it fires per-group.

  2. Verifier initialization order.  The original creates the GeneralVerifier
     (which loads the vLLM model onto the GPU) *before* the tinker training
     client.  In rl/train.py, the training client is created first, and the
     dataset builder (which creates the verifier) runs second.  If both share
     a local GPU, the reversed order may cause the verifier's
     gpu_memory_utilization=0.7 allocation to fail because the training
     client already claimed memory.  When tinker uses a remote service
     (base_url != None) this is not a concern.

  3. Verifier concurrency.  vllm.LLM is not thread-safe: generate() mutates
     internal engine state (adds requests then drains them in a loop) with no
     locking.  Since rl/train.py runs all group rollouts concurrently via
     asyncio.gather, and each group's compute_group_rewards() calls the
     shared verifier, we must serialize access.  We use an asyncio.Lock +
     asyncio.to_thread to ensure only one verify_batch() call runs at a time
     while still not blocking the event loop for other coroutines.

Original: tinker_scripts/tinker_train_general_reasoner.py
Based on: tinker_cookbook/recipes/rl_loop.py
Migrated to: tinker_cookbook/rl/train.py
"""

import asyncio
import logging
import math
import re
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Callable, Sequence

import chz
import datasets
import tinker
from tinker.types import LossFnType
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
from vllm import LLM, SamplingParams

logger = logging.getLogger(__name__)

QUESTION_SUFFIX = (
    " Please reason step by step, and put your final answer within \\boxed{}."
)

VERIFIER_PROMPT_TEMPLATE = (
    "User: ### Question: {question}\n\n"
    "### Ground Truth Answer: {ground_truth}\n\n"
    "### Student Answer: {student_answer}\n\n"
    "For the above question, please verify if the student's answer is equivalent to the ground truth answer.\n"
    "Do not solve the question by yourself; just check if the student's answer is equivalent to the ground truth answer.\n"
    'If the student\'s answer is correct, output "Final Decision: Yes". '
    'If the student\'s answer is incorrect, output "Final Decision: No". Assistant:'
)

VERIFIER_PASS_TAG = "Final Decision: Yes"


# ---------------------------------------------------------------------------
# Answer extraction utilities
# ---------------------------------------------------------------------------

def extract_last_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} content from *text*."""
    pattern = r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"
    matches = list(re.finditer(pattern, text))
    if matches:
        return matches[-1].group(1)
    return None


def extract_last_final_answer(text: str) -> str | None:
    """Try several candidate patterns to extract a final answer from *text*."""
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
    boxed_answer = extract_last_boxed(solution_str)
    if boxed_answer:
        return boxed_answer
    return extract_last_final_answer(solution_str)


# ---------------------------------------------------------------------------
# General Verifier (uses a vLLM model to judge student answers)
# ---------------------------------------------------------------------------

class GeneralVerifier:
    def __init__(self, model_name: str):
        self.llm = LLM(model=model_name, gpu_memory_utilization=0.7)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.sampling_params = SamplingParams(temperature=0, max_tokens=2048)
        self._lock = asyncio.Lock()

    def _truncate_response(self, response: str | None) -> str:
        if response is None:
            return ""
        return self.tokenizer.decode(self.tokenizer.encode(response)[-1024:])

    def verify_batch(
        self,
        questions: list[str],
        ground_truths: list[str],
        responses: list[str],
    ) -> list[float]:
        student_answers = [extract_solution(resp) for resp in responses]
        ground_truths = [self._truncate_response(gt) for gt in ground_truths]
        student_answers = [self._truncate_response(sa) for sa in student_answers]

        messages = [
            VERIFIER_PROMPT_TEMPLATE.format(
                question=q, ground_truth=gt, student_answer=sa
            )
            for q, gt, sa in zip(questions, ground_truths, student_answers)
        ]
        outputs = self.llm.generate(messages, sampling_params=self.sampling_params)
        verifier_responses = [out.outputs[0].text.strip() for out in outputs]

        rewards: list[float] = []
        for vr, gt, sa in zip(verifier_responses, ground_truths, student_answers):
            try:
                if VERIFIER_PASS_TAG in vr:
                    sa_len = len(self.tokenizer.encode(sa))
                    gt_len = len(self.tokenizer.encode(gt))
                    diff = min(abs(sa_len - gt_len), 10)
                    rewards.append(1.0 - diff * 0.05)
                else:
                    rewards.append(0.0)
            except Exception as e:
                logger.warning(
                    f"Error verifying: {e}, verifier_response: {vr}, "
                    f"ground_truth: {gt}, student_answer: {sa}"
                )
                rewards.append(0.0)
        return rewards


# ---------------------------------------------------------------------------
# RL Environment
# ---------------------------------------------------------------------------

class GeneralReasonerEnv(Env):
    """Single-turn environment for general reasoning with deferred reward.

    The reward is always 0 from ``step()``; the actual reward is computed by
    ``GeneralReasonerGroupBuilder.compute_group_rewards()`` using a batch
    verifier call across the whole group.
    """

    def __init__(
        self,
        question: str,
        answer: str,
        renderer: renderers.Renderer,
    ):
        self.question = question
        self.answer = answer
        self.renderer = renderer
        self.response_content: str | None = None

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        message: list[renderers.Message] = [
            {"role": "user", "content": self.question + QUESTION_SUFFIX}
        ]
        model_input = self.renderer.build_generation_prompt(message)
        return model_input, self.renderer.get_stop_sequences()

    async def step(self, action: Action) -> StepResult:
        parsed_message, _ = self.renderer.parse_response(action)
        self.response_content = parsed_message["content"]

        logtree.log_text(f"Question: {self.question}")
        logtree.log_text(f"Response: {self.response_content}")
        logtree.log_text(f"Ground Truth: {self.answer}")

        return StepResult(
            reward=0.0,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.renderer.get_stop_sequences(),
        )


# ---------------------------------------------------------------------------
# EnvGroupBuilder – batch-verifies all trajectories in a group
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GeneralReasonerGroupBuilder(EnvGroupBuilder):
    env_thunk: Callable[[], GeneralReasonerEnv]
    num_envs: int
    verifier: GeneralVerifier
    dataset_name: str = "general_reasoner"

    async def make_envs(self) -> Sequence[Env]:
        return [self.env_thunk() for _ in range(self.num_envs)]

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        # NOTE: This is called per-group (group_size samples) by do_group_rollout().
        # The original script batched verification across the entire training batch
        # (batch_size * group_size samples) in a single vLLM call, which is
        # substantially more efficient.  The rl/train.py framework does not expose
        # a batch-level reward hook, so we accept per-group granularity here.
        #
        # vllm.LLM.generate() is NOT thread-safe (no internal locking), and
        # rl/train.py runs all groups concurrently.  The asyncio.Lock ensures
        # only one verify_batch runs at a time; to_thread avoids blocking the
        # event loop so other coroutines (e.g. sampling) can still progress.
        envs: list[GeneralReasonerEnv] = list(env_group)  # type: ignore[arg-type]
        questions = [env.question for env in envs]
        answers = [env.answer for env in envs]
        responses = [env.response_content or "" for env in envs]

        async with self.verifier._lock:
            rewards = await asyncio.to_thread(
                self.verifier.verify_batch, questions, answers, responses
            )

        for env, reward in zip(envs, rewards):
            logtree.log_text(
                f"Verified: reward={reward:.2f} | Q={env.question[:80]}..."
            )

        return [(reward, {"correct": float(reward > 0)}) for reward in rewards]

    def logging_tags(self) -> list[str]:
        return [self.dataset_name]


# ---------------------------------------------------------------------------
# RLDataset
# ---------------------------------------------------------------------------

class GeneralReasonerDataset(RLDataset):
    def __init__(
        self,
        batch_size: int,
        group_size: int,
        renderer: renderers.Renderer,
        verifier: GeneralVerifier,
        seed: int = 0,
    ):
        ds = datasets.load_dataset("TIGER-Lab/WebInstruct-verified")
        assert isinstance(ds, datasets.DatasetDict)
        self.ds = ds["train"].shuffle(seed=seed)
        self.batch_size = batch_size
        self.group_size = group_size
        self.renderer = renderer
        self.verifier = verifier

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        batch_start = index * self.batch_size
        batch_end = min((index + 1) * self.batch_size, len(self.ds))
        assert batch_start < batch_end, "Incorrect batch size"
        return [
            GeneralReasonerGroupBuilder(
                env_thunk=partial(
                    GeneralReasonerEnv,
                    row["question"],
                    row["answer"],
                    self.renderer,
                ),
                num_envs=self.group_size,
                verifier=self.verifier,
            )
            for row in self.ds.select(range(batch_start, batch_end))
        ]

    def __len__(self) -> int:
        return math.ceil(len(self.ds) / self.batch_size)


# ---------------------------------------------------------------------------
# RLDatasetBuilder (constructed via chz, used by rl/train.py Config)
# ---------------------------------------------------------------------------

@chz.chz
class GeneralReasonerDatasetBuilder(RLDatasetBuilder):
    batch_size: int
    model_name_for_tokenizer: str
    renderer_name: str
    group_size: int
    verifier_model_name: str = "TIGER-Lab/general-verifier"
    seed: int = 0

    async def __call__(self) -> tuple[GeneralReasonerDataset, None]:
        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=tokenizer)
        # NOTE: rl/train.py creates the training client *before* calling this
        # builder, so the verifier's vLLM model loads after the training client.
        # The original script loaded the verifier first.  If both compete for
        # the same local GPU, the reversed order may cause OOM here.
        verifier = GeneralVerifier(self.verifier_model_name)
        dataset = GeneralReasonerDataset(
            batch_size=self.batch_size,
            group_size=self.group_size,
            renderer=renderer,
            verifier=verifier,
            seed=self.seed,
        )
        return dataset, None


# ---------------------------------------------------------------------------
# CLI configuration & entry point
# ---------------------------------------------------------------------------

@chz.chz
class CLIConfig:
    # Model
    model_name: str = "Qwen/Qwen3-8B-Base"
    lora_rank: int = 32
    renderer_name: str | None = None
    load_checkpoint_path: str | None = None

    # Verifier
    verifier_model_name: str = "TIGER-Lab/general-verifier"

    # Data
    seed: int = 0

    # Training hyper-parameters
    group_size: int = 8
    groups_per_batch: int = 1024
    learning_rate: float = 4e-5
    max_tokens: int = 8192
    temperature: float = 1.0
    num_substeps: int = 1
    loss_fn: LossFnType = "importance_sampling"

    # Logging
    log_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None

    # Eval & checkpointing
    eval_every: int = 0
    save_every: int = 20

    # Service
    base_url: str | None = None


async def cli_main(cli_config: CLIConfig):
    renderer_name = (
        cli_config.renderer_name
        or model_info.get_recommended_renderer_name(cli_config.model_name)
    )
    model_slug = cli_config.model_name.replace("/", "-")
    run_name = (
        f"general-reasoner-{model_slug}-"
        f"{cli_config.lora_rank}rank-{cli_config.learning_rate}lr-"
        f"{cli_config.group_size}group-{cli_config.groups_per_batch}batch-"
        f"{cli_config.loss_fn}-seed{cli_config.seed}-"
        f"{datetime.now().strftime('%Y-%m-%d-%H-%M')}"
    )
    log_path = (
        cli_config.log_path
        or f"/tmp/tinker-examples/general_reasoner/{run_name}"
    )
    wandb_name = cli_config.wandb_name or run_name

    config = Config(
        learning_rate=cli_config.learning_rate,
        dataset_builder=GeneralReasonerDatasetBuilder(
            batch_size=cli_config.groups_per_batch,
            model_name_for_tokenizer=cli_config.model_name,
            renderer_name=renderer_name,
            group_size=cli_config.group_size,
            verifier_model_name=cli_config.verifier_model_name,
            seed=cli_config.seed,
        ),
        model_name=cli_config.model_name,
        lora_rank=cli_config.lora_rank,
        max_tokens=cli_config.max_tokens,
        temperature=cli_config.temperature,
        wandb_project=cli_config.wandb_project,
        wandb_name=wandb_name,
        log_path=log_path,
        base_url=cli_config.base_url,
        load_checkpoint_path=cli_config.load_checkpoint_path,
        num_substeps=cli_config.num_substeps,
        eval_every=cli_config.eval_every,
        save_every=cli_config.save_every,
        loss_fn=cli_config.loss_fn,
        remove_constant_reward_groups=True,
    )

    await main(config)


if __name__ == "__main__":
    cli_config = chz.entrypoint(CLIConfig)
    asyncio.run(cli_main(cli_config))

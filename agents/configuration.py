"""Pipeline configuration model: state slots, read masks, scheduler, activation
step, round operator.

Terminology alignment:
  Agent           - "Agent" (triple pi^-, T^lm_tau, pi^+)
  PipelineConfig  - "Pipeline configuration" (Z, d_Z, read masks)
  Scheduler       - static or data-dependent
  RepairLoop      - data-dependent scheduler for the code-generation task
  PipelineConfig.run() - the "round operator" P(z, ·)

z_{t+1} = f_k(z_t; tau_k), where f_k is deterministic prompt encoding +
stochastic decoding, and randomness enters only through model sampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from core.model_interface import generate

PromptEncodeFn = Callable[[dict], str]
DecodeFn = Callable[[str], str]


@dataclass
class Agent:
    """Agent over (X, d_X).

    pi^- (prompt encoding)    - prompt_encode: dict[slot -> text] -> str
    T^lm_tau (language model) - Ollama generate() at temperature tau
    pi^+ (decoding)           - decode: str -> str

    Encoding and decoding are deterministic, only the model call is stochastic.

    read_mask  -- R_k: the slots this agent reads from the
                  shared configuration Z before encoding its prompt.
    write_slot -- the single slot z_k this agent overwrites after decoding
    """

    role: str
    model: str
    prompt_encode: PromptEncodeFn
    read_mask: list[str]
    write_slot: str
    decode: DecodeFn = field(default=lambda s: s.strip())

    def step(self, state: dict, temperature: float, seed: int) -> str:
        """Masked action f_k(z_t; tau_k): read R_k slots, encode, sample, decode.
        """
        read_state = {k: state.get(k) for k in self.read_mask}
        prompt = self.prompt_encode(read_state)
        raw = generate(model=self.model, prompt=prompt, temperature=temperature, seed=seed)
        return self.decode(raw)


@dataclass
class PipelineConfig:
    """Pipeline configuration and round operator.
    Shared configuration Z = X_1 × … × X_n, a static or data-dependent
    scheduler sigma, and the "round operator" P(z, ·) that maps an initial
    configuration to the law of the terminal configuration after one full pass.

    `agents` is the static activation sequence sigma(z) = {1,2,...,n} in
    fixed order. The optional `repair_loop` re-activates a sub-sequence while a condition on the
    configuration holds, realising the data-dependent scheduler.

    run() is the empirical implementation of the round operator P.
    """

    agents: list[Agent]
    repair_loop: Optional["RepairLoop"] = None

    def run(self, z0: str, temperature: float, seed_base: int) -> dict:
        """Round operator P(z_0, ·): execute the activation sequence to
        termination and return the terminal configuration z_tau_H.

        "activation step Φ" iterated until the halting set is reached (hitting time tau_H).
        """
        state: dict = {"z0": z0}
        for k, agent in enumerate(self.agents):
            state[agent.write_slot] = agent.step(state, temperature, seed_base + k)

        if self.repair_loop is not None:
            state["_repair_iterations"] = self.repair_loop.run(
                self.agents, state, temperature, seed_base
            )

        return state



@dataclass
class RepairLoop:
    """Data-dependent scheduler for the code-generation repair task.

    Implements "data-dependent scheduler" and the hitting
    time tau_H for the code-generation pipeline: the loop
    halts when is_failure(state[condition_slot]) is False or max_iterations
    is exhausted.

    repair_agent - the agent that rewrites target_slot on each failure
    retest_agent - the agent that re-evaluates condition_slot
    """

    repair_agent: Agent
    retest_agent: Agent
    target_slot: str
    condition_slot: str
    is_failure: Callable[[str], bool]
    max_iterations: int = 3

    def run(self, agents: list[Agent], state: dict, temperature: float, seed_base: int) -> int:
        """Execute the repair loop; return tau_H (number of repair iterations used).

        tau_H = 0 means the initial pass already succeeded (no repair needed).
        tau_H = max_iterations means the budget was exhausted.
        """
        loop_seed = seed_base + 1000 * len(agents)
        for iteration in range(self.max_iterations):
            if not self.is_failure(state.get(self.condition_slot, "")):
                return iteration
            state[self.target_slot] = self.repair_agent.step(
                state, temperature, loop_seed + 2 * iteration
            )
            state[self.condition_slot] = self.retest_agent.step(
                state, temperature, loop_seed + 2 * iteration + 1
            )
        return self.max_iterations

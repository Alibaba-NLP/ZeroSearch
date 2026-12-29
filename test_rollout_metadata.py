import unittest
from unittest.mock import Mock

import numpy as np
import torch

from llm_agent.generation import GenerationConfig, LLMGenerationManager
from verl import DataProto


class ValidationMetadataTest(unittest.TestCase):
    def test_search_turn_and_final_turn_keep_validation_settings(self):
        for num_gpus in (1, 2):
            with self.subTest(num_gpus=num_gpus):
                config = GenerationConfig(max_turns=1, max_start_length=2, max_prompt_length=8,
                                          max_response_length=4, max_obs_length=2, num_gpus=num_gpus)
                worker = Mock()
                manager = LLMGenerationManager(Mock(pad_token_id=0), worker, config, is_validation=True)
                expected = {"do_sample": False, "validate": True, "eos_token_id": 9}
                ids = torch.tensor([[1, 2]])
                batch = DataProto.from_dict(
                    {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                     "position_ids": torch.tensor([[0, 1]])},
                    non_tensors={"question": np.array(["q"], dtype=object),
                                 "golden_answers": np.array(["a"], dtype=object)},
                    meta_info=expected.copy(),
                )
                seen = []

                def generate(prompts):
                    seen.append((len(prompts), prompts.meta_info.copy()))
                    return DataProto.from_dict({"responses": torch.full((len(prompts), 1), 3)})

                worker.generate_sequences.side_effect = generate
                manager._postprocess_responses = lambda ids: (ids, ["action"])
                manager._process_next_obs = lambda obs: torch.tensor([[4]])
                manager.execute_predictions = Mock(side_effect=[
                    (["hit"], [0], [1], [1]), ([""], [1], [1], [0]),
                ])

                manager.run_llm_loop(batch, "google", 1, 2, ids)
                self.assertEqual(seen, [(num_gpus, expected), (num_gpus, expected)])

"""Explicit CPU test allowlist. Never use discovery: other tests execute a model or tokenizer."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',WANDB_MODE='disabled')
import sys,unittest,contextlib,importlib
from unittest.mock import patch
from pathlib import Path
import plan

SAFE=['test_refs','test_sft_gate','test_pack','test_contract','test_view','test_checkpoint',
      'test_training.Pipeline.test_scale','test_training.Pipeline.test_selection','test_guards','test_cpu']


def main():
    os.chdir(Path(__file__).resolve().parent)
    import torch
    for name in plan.SRC:
        importlib.import_module(name)
    print('Runtime',plan.runtime(),flush=True)
    with contextlib.ExitStack() as stack:
        for name in ['torch.cuda._lazy_init','torch.nn.Module._call_impl','torch.optim.AdamW.step',
                     'torch.Tensor.backward','be_tokenizer.ByteBPE.__init__','be_tokenizer.fit',
                     'be_tokenizer.metrics','be_tokenizer.load','decoder.Decoder.__init__',
                     'train.run','prepare.prepare','update.update','evaluate.evaluate']:
            stack.enter_context(patch(name,side_effect=AssertionError('forbidden in CPU checks: '+name)))
        suite=unittest.defaultTestLoader.loadTestsFromNames(SAFE)
        result=unittest.TextTestRunner(verbosity=2 if '-v' in sys.argv else 1).run(suite)
        if not result.wasSuccessful() or result.skipped or torch.cuda.is_initialized():
            raise SystemExit(1)
    print('Guarded CPU checks passed, CUDA not initialized.')


if __name__=='__main__':
    main()

import jax; jax.config.update("jax_default_matmul_precision", "highest")
from transformers import Qwen2_5_VLForConditionalGeneration

from qwen2_5_vl_jax.conv3d import test_forward_conv3d
from qwen2_5_vl_jax.patch_embed import test_forward_patch_embed

def main():
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

    test_forward_conv3d(model)
    test_forward_patch_embed(model)
    print('✅ All tests passed!')

if __name__ == '__main__':
    main()

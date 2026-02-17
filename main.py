from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

# Load the model
model_path = "./models/GLM-OCR-bf16"
model, processor = load(model_path)
config = load_config(model_path)

prompt = "Text Recognition:"
formatted_prompt = apply_chat_template(processor, model.config, prompt, num_images=1)
# Extract the prompt string if formatted_prompt is a list of dicts
if isinstance(formatted_prompt, list):
    formatted_prompt = formatted_prompt[0].get("content", "") if formatted_prompt else ""

try:
    result = generate(
        model,
        processor,
        formatted_prompt,
        image=["./img/gp_memo.jpg"],
        max_tokens=512,
        verbose=True,
    )
    print(result)
except UnicodeDecodeError as e:
    print("\n\n⚠️  UTF-8 decoding error occurred during tokenization")
    print(f"Error details: {e}")
    print("\nNote: The model generated the partial output shown above.")
    print("This is a known tokenizer issue with certain text sequences in mlx-vlm.")

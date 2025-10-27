# Product Price Predictor (Llama-3.2-3B QLoRA Fine-Tune)

This repository contains a model fine-tuned to predict the price of a product given its text description.

The project uses QLoRA (4-bit quantization with LoRA adapters) to efficiently fine-tune the `meta-llama/Llama-3.2-3B` base model on a single T4 GPU in a Kaggle Notebook environment. The model is trained to generate a single output: the product's price.

## Project Details

  * **Base Model:** `meta-llama/Llama-3.2-3B`
  * **Fine-Tuning Technique:** QLoRA (4-bit `nf4` quantization)
  * **Libraries:** `transformers`, `peft`, `trl`, `bitsandbytes`
  * **Logging:** `wandb` (Weights & Biases)

-----

## Dataset

This model was trained on the `ed-donner/pricer-data` dataset from Hugging Face.

A large subset of the data was used for this project:

  * **Training Samples:** 75,000
  * **Test Samples:** 2,000 (for evaluation)

### Prompt Format

The model was trained in a simple prompt-completion format. All training examples followed this structure:

```
{product_description_text}

Price is ${price}
```

A data cleaning step was applied to the training set to ensure all prompts matched this clean format, removing any "leaked" answers from the prompt portion.

-----

## Training & Evaluation

### Evaluation Metric

The model's performance is measured by the **Mean Absolute Error (MAE)**, which is the average dollar amount of the prediction error.

`MAE = abs(predicted_price - actual_price)`

### Training Hyperparameters

| Parameter | Value |
| :--- | :--- |
| `base_model` | `meta-llama/Llama-3.2-3B` |
| `epochs` | 1 |
| `batch_size` | 8 |
| `total_steps` | \~9375 (75,000 samples / batch size 8) |
| `learning_rate` | `1e-4` |
| `lr_scheduler_type` | `cosine` |
| `optimizer` | `paged_adamw_32bit` |
| `lora_r` (Rank) | 32 |
| `lora_alpha` | 64 |
| `target_modules` | `["q_proj", "v_proj", "k_proj", "o_proj"]` |
| `quantization` | 4-bit (`nf4`) |
| `compute_dtype` | `bfloat16` |

### Results

The fine-tuning process significantly improved the model's ability to accurately predict prices, as shown by the reduction in Mean Absolute Error on the **2,000-sample test set**.

| Model | Mean Absolute Error (MAE) |
| :--- | :--- |
| **Base Model (Zero-Shot)** | **`$XX.XX`** |
| **Fine-Tuned Model (1 Epoch)** | **`$YY.YY`** |

*(You will need to fill in these values after your final evaluation run)*

-----

## How to Use (Inference)

You can easily load the 4-bit base model and attach the fine-tuned adapters from the Hugging Face Hub to run predictions.

*Note: Replace `karim-afifi/pricer-YYYY-MM-DD_HH.MM.SS` with the actual name of your model on the Hub.*

```python
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# --- 1. Load the 4-bit Base Model ---

base_model_id = "meta-llama/Llama-3.2-3B"
adapter_model_id = "karim-afifi/pricer-YYYY-MM-DD_HH.MM.SS" # <-- REPLACE THIS

# Quantization config
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4"
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# Load base model
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=quant_config,
    device_map="auto",
)

# --- 2. Load the PEFT Adapters ---
model = PeftModel.from_pretrained(model, adapter_model_id)
model.eval()

# --- 3. Utility function to extract price ---
def extract_price(s):
    if "Price is $" in s:
        contents = s.split("Price is $")[1]
        contents = contents.replace(',','').replace('$','')
        match = re.search(r"[-+]?\d*\.\d+|\d+", contents)
        return float(match.group()) if match else 0
    return 0

# --- 4. Run Prediction ---
product_description = "How much does this cost to the nearest dollar? Power Stop Rear Z26 Truck and Tow Brake Kit with Calipers"
prompt = f"{product_description}\n\nPrice is $"

# Tokenize
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

# Generate
# Note: The script's functions used torch.no_grad() and autocast,
# which are best practices for inference.
with torch.no_grad():
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model.generate(
            **inputs, 
            max_new_tokens=10, 
            num_return_sequences=1
        )
response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

# Extract
predicted_price = extract_price(response_text)

print(f"Product: {product_description}")
print(f"Full Response: {response_text}")
print(f"Predicted Price: ${predicted_price:.2f}")

```

-----

## How to Replicate (Training)

1.  **Environment:** This project was developed in a Kaggle Notebook with a T4 GPU.
2.  **Dependencies:** Install the exact pinned libraries:
    ```bash
    # Install PyTorch first
    !pip install -q --upgrade torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124

    # Install other libraries
    !pip install -q --upgrade requests==2.32.3 bitsandbytes==0.46.0 transformers==4.48.3 accelerate==1.3.0 datasets==3.2.0 peft==0.14.0 trl==0.14.0 matplotlib wandb
    ```
3.  **Secrets:** Set up your `HF_TOKEN` (with write access) and `WANDB_API_KEY` in the Kaggle Secrets manager.
4.  **Run Notebook:** The entire pipeline is contained in the `.ipynb` file. You can run all cells sequentially to:
      * Load and sample the dataset (75k train, 2k test).
      * Clean the training data.
      * Calculate the base model's zero-shot MAE.
      * Configure and run the SFTTrainer for 1 epoch.
      * Push the final adapters to the Hugging Face Hub.
      * Calculate and print the final fine-tuned MAE.
# Probing Fine-tuning Mechanisms: A Mechanistic Interpretability Study using Sparse Autoencoders

This repository contains the code and resources for the Master's Thesis: **"Probing Fine-tuning Mechanisms: A Mechanistic Interpretability Study using Sparse Autoencoders"** by **Alessandro Mattia Valente** (Sapienza Università di Roma, 2025).

## ⚠️ Disclaimer: A Note on the Code

**I apologize for the current state of the repository!** This code was migrated directly from my local machine immediately after submitting my thesis. As a result, it is a bit messy—some file paths might be hardcoded, some notebooks might need minor adjustments to run, and a few auxiliary files might be missing.

I promise to check back on this repository soon to:
* Refactor and clean up the codebase.
* Organize the file structure.
* Ensure the environment setup is seamless.

In the meantime, I hope the code provided is sufficient to understand the core logic and objectives of the work. If you have questions, please feel free to reach out.

## 📖 Project Objective

The goal of this work is to investigate the internal changes within the **Gemma-2-2B** Large Language Model (LLM) when it is fine-tuned for a specialized task—specifically, **International Patent Classification (IPC)** using patent abstracts.

To achieve this, we employ **Mechanistic Interpretability** techniques, specifically **Sparse Autoencoders (SAEs)**, to:
1. Extract and analyze features from the intermediate MLP layer activations of both the base pre-trained model and the fine-tuned version.
2. Quantify feature preservation and modification (feature splitting/merging) induced by fine-tuning.
3. Assess feature specificity relative to IPC categories.
4. Visualize the structural organization of the feature space using clustering techniques.

## 📂 Repository Structure

The repository is organized as follows:

### 📄 Thesis Documents
* `Thesis/tesiv_alessandro_valente.pdf`: The full Master's Thesis document.
* `Thesis/slides_deff.pdf`: Presentation slides summarizing the work.

### 📓 Code & Notebooks
The code relies heavily on `sae_lens`, `transformer_lens`, and `sae_vis` for training and analyzing Sparse Autoencoders.

#### 1. SAE Training & Fine-tuning
* **`FinetuningGemmaSAE.ipynb`**: Code for training or fine-tuning a Sparse Autoencoder (SAE) on the model's activations. This script likely utilizes the `LanguageModelSAERunner` from `sae_lens` to train an SAE on the target data.
* **`SAE_on_finetuned_gemma.ipynb`**: Specifically targets the application or training of an SAE on the **fine-tuned** version of Gemma.
* **`StoreGemmaActivations.ipynb`**: A utility notebook to cache or store model activations, facilitating efficient SAE training or analysis.

#### 2. Analysis & Comparisons
* **`Analysis_(full_model)_def_base.ipynb`**: Main analysis script for the **base model**. It likely contains code to extract features, compute activation statistics, and visualize feature distributions using techniques like UMAP.
* **`ComparisonsOfTheSAEs.ipynb`**: The core comparative study. This notebook calculates metrics such as cosine similarity between the base and fine-tuned SAE dictionaries to identify stable, modified, and novel features.
* **`GemmaFeatures.ipynb`**: Exploratory notebook for inspecting individual features and their activations on specific inputs.
* **`TestVari.ipynb`**: A scratchpad notebook for various tests and experiments.

## 🛠️ Dependencies

To run the notebooks, you will primarily need the following libraries:

* **PyTorch** (`torch`)
* **SAE Lens** (`sae_lens`) - *Core library for training and analyzing SAEs.*
* **Transformer Lens** (`transformer_lens`) - *For hooking into LLM internals.*
* **SAE Vis** (`sae_vis`) - *For visualizing features.*
* **CircuitsVis** - *For interpretability visualizations.*
* **UMAP-learn** & **HDBSCAN** - *For clustering and dimensionality reduction.*
* **Datasets** (HuggingFace)

```bash
pip install torch sae_lens transformer_lens umap-learn hdbscan datasets
pip install git+[https://github.com/callummcdougall/CircuitsVis.git#subdirectory=python](https://github.com/callummcdougall/CircuitsVis.git#subdirectory=python)
pip install git+[https://github.com/callummcdougall/sae_vis.git](https://github.com/callummcdougall/sae_vis.git)

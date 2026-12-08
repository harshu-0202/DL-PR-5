# DL_PR6 --- Opening the Transformer: Attention, Encoder, Decoder and Inference

A hands-on Deep Learning practical exploring the Transformer
architecture, from the fundamentals of attention to encoder-decoder
models, text generation, inference, and evaluation.

## Project Overview

This Jupyter Notebook demonstrates how Transformer models process and
generate natural language. It combines mathematical implementations from
scratch with experiments using pretrained models from the Hugging Face
Transformers ecosystem.

The practical also evaluates a pretrained sentiment classifier on a
sample of 200 IMDB test reviews and builds a small text-processing
toolkit.

## Objectives

-   Understand the history, motivation, impact, and limitations of
    Transformer models.
-   Explore tokenization, batching, padding, and model configuration.
-   Implement scaled dot-product attention and understand Query, Key,
    and Value vectors.
-   Study multi-head attention, positional information, and Layer
    Normalization.
-   Understand Transformer encoder blocks, causal masking, and padding
    masks.
-   Compare encoder-only, decoder-only, and encoder-decoder model
    families.
-   Explore cross-attention, autoregressive generation, decoding
    strategies, and KV caching.
-   Evaluate sentiment classification and investigate truncation length,
    computational cost, and hallucination.

## Tasks Covered

### Task 1 --- Introduction, History, Pipelines & Tokenizer

-   Run a sentiment-analysis pipeline.
-   Review key milestones in Transformer development.
-   Explore tokenization, input IDs, attention masks, batching, and
    padding.
-   Inspect the anatomy and configuration of a pretrained DistilBERT
    model.

### Task 2 --- Self-Attention & Scaled Dot-Product Attention

-   Understand Query, Key, and Value vectors.
-   Implement scaled dot-product attention from scratch.
-   Examine why attention scores are divided by the square root of the
    key dimension.
-   Explore Luong dot attention.
-   Demonstrate why self-attention needs positional information.
-   Compare an implementation with attention from a real DistilBERT
    model.

### Task 3 --- Multi-Head Attention, Positional Encoding & Layer Normalization

-   Explore multi-head attention and real attention heads.
-   Examine head diversity using attention entropy.
-   Implement sinusoidal positional encoding.
-   Inspect learned positional embeddings.
-   Implement Layer Normalization and compare it with Batch
    Normalization.

### Task 4 --- Transformer Encoder Architecture & Masked Self-Attention

-   Understand the Transformer encoder block.
-   Inspect a pretrained encoder and its parameters.
-   Use an encoder for fill-mask prediction.
-   Visualize bidirectional attention.
-   Implement a causal mask and inspect masking in GPT-2.
-   Compare padding masks with causal masks.

### Task 5 --- Cross-Attention, Decoder Architecture & Inference

-   Compare encoder-only, decoder-only, and encoder-decoder
    architectures.
-   Understand cross-attention: decoder queries attend to encoder keys
    and values.
-   Use T5-small for English-to-French translation and summarization.
-   Visualize cross-attention.
-   Implement a manual greedy generation loop with GPT-2.
-   Compare greedy decoding, beam search, temperature sampling, and
    top-k/top-p sampling.
-   Measure the effect of KV caching on generation speed.

### Task 6 --- Mini Application, Evaluation & Disadvantages in Practice

-   Evaluate a pretrained sentiment model on 200 IMDB test reviews.
-   Calculate accuracy, precision, recall, and F1 score.
-   Compare different input truncation lengths.
-   Measure inference time at different sequence lengths.
-   Check GPT-2 continuations against a small set of factual keywords.
-   Build a `text_toolkit` that returns sentiment, confidence score,
    summary, and French translation.

## Models and Dataset

  ---------------------------------------------------------------------------------------
  Resource                                            Purpose
  --------------------------------------------------- -----------------------------------
  `distilbert-base-uncased-finetuned-sst-2-english`   Sentiment classification and
                                                      encoder experiments

  `gpt2`                                              Causal language modelling and text
                                                      generation

  `t5-small`                                          English-to-French translation and
                                                      summarization

  IMDB dataset                                        Evaluation on 200 shuffled test
                                                      reviews
  ---------------------------------------------------------------------------------------

The notebook loads the IMDB test split through the Hugging Face
`datasets` library. It shuffles the split with seed `42` and selects 200
reviews.

## Technologies Used

-   Python
-   Jupyter Notebook
-   PyTorch
-   Hugging Face Transformers
-   Hugging Face Datasets
-   NumPy
-   Pandas
-   Matplotlib
-   Seaborn
-   Scikit-learn

## Installation

Use Python 3.9 or later where possible. Install the required packages:

``` bash
pip install numpy pandas matplotlib seaborn torch transformers datasets scikit-learn jupyter
```

Depending on your system, install the PyTorch build appropriate for your
CPU or CUDA environment from the official PyTorch installation
instructions.

## Run the Project

1.  Download or clone this repository.

2.  Open a terminal in the project folder.

3.  Install the dependencies listed above.

4.  Start Jupyter Notebook:

    ``` bash
    jupyter notebook
    ```

5.  Open `DL_PR_5.ipynb` (or the notebook filename used in your
    repository).

6.  Run the cells from top to bottom.

The notebook downloads pretrained model weights and the IMDB dataset
when required. An internet connection may be needed on the first run.

## Outputs and Visualizations

The notebook creates a `plots/` directory and saves figures through the
`savefig()` helper. Visual outputs include attention heatmaps,
positional-encoding demonstrations, model-analysis plots, truncation
comparisons, and sequence-length timing comparisons.

The notebook also displays tables and generated text for sentiment
analysis, translation, summarization, decoding strategies, and the
hallucination check.

## Important Notes

-   Model downloads may take time and require an internet connection.
-   Running on a GPU can improve performance, but a CPU can be used with
    longer execution times.
-   Timing results depend on hardware, software versions, and system
    load.
-   The IMDB evaluation uses a reproducible shuffled sample of 200 test
    reviews; results may differ if the dataset or model versions change.
-   The GPT-2 hallucination check is a small keyword-based
    demonstration, not a comprehensive factuality benchmark.
-   Generated summaries and translations should be reviewed for
    accuracy.
-   Attention visualizations are useful for exploration but should not
    automatically be treated as complete explanations of model
    behaviour.

## Suggested Repository Structure

``` text
Transformer-Practical/
│
├── DL_PR_5.ipynb
├── README.md
└── plots/
    ├── generated-visualizations.png
    └── ...
```

The `plots/` folder is created by the notebook when it runs. Individual
figure filenames are saved by the notebook's `savefig()` calls.

## Learning Outcomes

After completing this practical, you should be able to:

-   Explain how self-attention and multi-head attention work.
-   Describe the roles of Query, Key, and Value.
-   Explain positional encoding, residual connections, and Layer
    Normalization.
-   Distinguish bidirectional, causal, and cross-attention.
-   Compare encoder-only, decoder-only, and encoder-decoder
    Transformers.
-   Explain autoregressive generation and common decoding strategies.
-   Interpret basic sentiment-classification metrics and practical
    Transformer limitations.

## Author

**Name:** Prajapati Harshil\
**Project:** Deep Learning Practical --- Transformer Architecture\
**Notebook:** `DL_PR_5.ipynb`

------------------------------------------------------------------------

If you found this project useful, consider giving the repository a ⭐ on
GitHub.

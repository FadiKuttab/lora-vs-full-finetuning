# LoRA and full fine-tuning for banking intent classification with DistilBERT

[Project code](https://github.com/FadiKuttab/lora-vs-full-finetuning)  |  [Experiment notebook](https://github.com/FadiKuttab/lora-vs-full-finetuning/blob/main/notebooks/experiments.ipynb)

### Abstract

This study compares three ways to adapt DistilBERT to the 77 customer intents in Banking77. Training only a classifier on top of a frozen encoder gave 52.53% test accuracy. Full fine-tuning reached 89.87%. Low-rank adaptation (LoRA) at rank 16 reached 89.38% while training 98.59% fewer parameters than full fine-tuning. On a single Tesla T4, this reduced peak allocated GPU memory by 44.12% and training time by 34.62%. Most of the accuracy gain came from allowing small changes within the encoder. Increasing the rank from 8 to 16 yielded just three additional correct predictions across 3,080 test queries.

## 1. Introduction

Consider two messages a bank might receive. “My card never arrived” and “The cash machine kept my card” both describe a customer without a card. The first customer needs help with delivery. The second needs help with a card retained by an ATM. A classifier that relies mainly on the word “card” will have trouble telling them apart.

A pretrained language model already uses context to represent words. One way to adapt it is to leave those representations fixed and train a classifier to map them to banking intents. Full fine-tuning also lets the model change the representations themselves. That freedom comes at a cost because the optimizer must maintain information for millions of weights.

LoRA keeps the original weights fixed and learns a small correction to selected layers. This lets DistilBERT change how it interprets a message without updating the entire encoder.

Can LoRA approach the test accuracy and macro F1 of full fine-tuning while reducing training time and GPU memory use? Does increasing the rank of the correction improve classification?

## 2. Related work

Casanueva et al. [1] introduced Banking77 to study fine-grained intent detection within one domain. Their work on pretrained sentence encoders motivates the frozen baseline in this study. It measures how much the classifier learns when the encoder provides the same features throughout training.

Sanh et al. [2] trained DistilBERT by transferring knowledge from a larger BERT model during pretraining. This process, called distillation, makes the encoder smaller. LoRA addresses a different cost. It reduces how many weights need to change when adapting that encoder to a new task. DistilBERT is small enough to fine-tune in full on the available GPU, so the cost of each training strategy can be measured directly.

<!-- page -->

## 3. How low-rank adaptation works

### From words to intent

DistilBERT splits a message into tokens and combines each token’s learned embedding with information about its position. Six Transformer blocks then refine those representations. Within a block, self-attention lets a token draw information from other tokens in the message [3].

For example, the representation of “card” can pick up information from “arrived” or “kept.” A query vector for one token is compared with the key vectors of all tokens. Dividing the scores by the square root of the head dimension helps keep the softmax function from placing nearly all the weight on one token too early. Softmax then converts the scores into weights that sum to one. The weighted average of the value vectors gives the attention output for that token in one head. DistilBERT combines the outputs of twelve heads, each with 64 dimensions.

The classifier uses the final representation of the first special token, [CLS], to produce 77 scores. The highest score determines the predicted intent. Changing a query projection can change which tokens receive attention. Changing a value projection can change the information they contribute. The experiment adapts both projections in every block.

Each block also uses a feed-forward network to process each token separately. Residual connections add the input of a layer back to its output, and layer normalization stabilizes the scale of the features. These parts of the encoder stay frozen in the LoRA runs.

### A smaller update to a large matrix

Hu et al. [4] proposed keeping a pretrained weight matrix W fixed and learning a correction through two smaller matrices, A and B. For an input vector x, the adapted projection, omitting the unchanged bias, is

$$y = Wx + (\alpha / r) B(Ax)$$

The first term is the original output. In the second term, A reduces 768 inputs to r values and B maps them back to 768 outputs. The correction can therefore vary along at most r independent directions. Only the correction has this rank limit. The pretrained matrix keeps all its original weights.

At rank 8, the adapter for one projection needs 768 × 8 + 8 × 768 = 12,288 trainable weights instead of 768 × 768 = 589,824. Two projections in each of six blocks give 147,456 adapter weights. Adding the 649,805 parameters of the classifier gives 797,261, the count observed in the rank-8 run.

The adapter starts with random entries in A and zeros in B. Its initial contribution is zero, yet B can receive a gradient through A. Setting both factors to zero would prevent either from learning through this product. The multiplier alpha divided by r controls the size of the correction for fixed A and B. The learning rate controls the optimizer’s step size as it updates the factors.

<!-- page -->

## 4. What the five runs test

### A single training example

One message in the training split asks, “For adding money, which currencies do you accept?” Its label is supported_cards_and_currencies. The model has to choose one of 77 intents. A message about a payment in a foreign currency might share several words with this example, so the phrase “adding money” could help distinguish the two requests.

Suppose the model gives the correct intent a low probability. Cross-entropy assigns a high loss to that prediction. During training, the optimizer uses gradients of the batch loss to change the model’s trainable parameters. What those gradients can change is the key difference between the five runs.

### What changes in each model?

In the head-only run, the classifier learns to associate the encoder’s existing features with the correct label. The encoder cannot learn a new way to represent “adding money.” This run measures how useful the pretrained features already are for the banking task.

In full fine-tuning, the same error can also change the embeddings, attention projections and feed-forward layers. This is the reference for measuring how much predictive performance the smaller updates retain.

In the LoRA runs, the classifier learns as before. In each attention layer, a second path takes the same input as the frozen projection and adds a correction to its output. For the example above, a query correction could change how strongly “currencies” attends to “adding money.” A value correction could change the information passed along from those tokens. This illustrates what an adapter can learn. The experiment measured classification outcomes and did not record individual attention patterns.

### Why vary the rank?

The first LoRA run used rank 8. Ranks 4 and 16 then tested whether a narrower or wider correction was useful. All three kept the same target layers, classifier, learning rate and training budget. A higher rank gives the correction more freedom, but extra capacity helps only if the task makes use of it.

At rank 8, alpha is 16. The adapter therefore adds twice its learned output to the frozen projection. Changing the rank to 16 doubles the number of adapter weights, but the 649,805 weights in the classification head stay the same. This is why the total trainable count rises from 797,261 to 944,717 rather than doubling.

The head-only and LoRA runs isolate the benefit of adding adapters under the same optimization settings. The comparison with full fine-tuning answers a practical question about the cost of each training strategy. Because full fine-tuning used a lower learning rate, that comparison cannot isolate the effect of freezing weights alone.

<!-- page -->

## 5. Experimental method

### Data and sequence length

Banking77 contains 13,083 English customer queries [1]. A stratified split of the original training data reserved 1,001 messages for validation and left 9,002 for training. All five runs used these same splits and the official test set of 3,080 messages.

![Figure 1. Training examples per intent, ordered by frequency. The dashed line marks the mean of 116.9. Counts ranged from 32 to 168.](../results/figures/class_distribution.png)

The median message contained 13 tokens including special tokens. A limit of 32 would have cut 643 training messages short. Raising the limit to 64 reduced that number to 27 (0.30%). The tokenizer padded shorter messages to 64 positions and marked the padding with an attention mask.

### Training conditions

Each run started from the same uncased DistilBERT checkpoint and a newly initialized classification head. Seed 42 controlled the data split, initialization and batch order. The baseline trained the head alone. Full fine-tuning updated all 67,012,685 parameters. The LoRA runs trained the head and the query and value adapters, with 5% dropout on the adapter branch.

Kalajdzievski [5] showed that scaling affects how well adapters learn at different ranks. Here, ranks 4, 8 and 16 used alpha values of 8, 16 and 32. This kept the multiplier at 2 across runs without guaranteeing equal update magnitudes.

AdamW minimized cross-entropy for three epochs of 282 batches, each with up to 32 messages. Backpropagation computed gradients for the trainable parameters before each update. Full fine-tuning used a learning rate of 0.00003 to limit changes to pretrained weights. The other runs used 0.0003. Every model was tested after epoch three.

The experiments ran on a Google Colab Tesla T4 using PyTorch 2.14.1+cu130, Transformers 4.57.3 and PEFT 0.18.0. The notebook records the split, model settings and measurement code.

<!-- page -->

## 6. Results

### Classification performance

Accuracy measures the share of messages classified correctly. Macro F1 gives every intent equal weight by averaging the F1 scores of the 77 classes. Each class’s F1 is the harmonic mean of precision and recall. This matters when an infrequent intent such as contactless payments failing has only 32 training examples.

Table 1. Performance on 3,080 test messages after three epochs.

| Method | Trainable weights | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Head only | 649,805 | 1,618 | 52.53% | 49.84% |
| LoRA, rank 4 | 723,533 | 2,724 | 88.44% | 88.50% |
| LoRA, rank 8 | 797,261 | 2,750 | 89.29% | 89.31% |
| LoRA, rank 16 | 944,717 | 2,753 | 89.38% | 89.44% |
| Full fine-tuning | 67,012,685 | 2,768 | 89.87% | 89.87% |

Adapting attention made the biggest difference. Compared with training the head alone, rank 4 added 73,728 trainable weights and increased the number of correct predictions by 1,106. Moving from rank 4 to 8 added another 73,728 weights for a gain of 26 predictions. Moving from rank 8 to 16 added twice as many weights for a gain of three.

### Learning over three epochs

![Figure 2. Training loss and validation macro F1. The loss is the mean cross-entropy per training message. The three LoRA curves nearly coincide by the final epoch.](../results/figures/learning.png)

After one epoch, rank 16 led full fine-tuning on validation macro F1 (81.87% versus 69.03%). By the final epoch full fine-tuning led narrowly (90.36% versus 90.19%). The learning rates differed, so the early lead cannot be attributed to LoRA alone.

<!-- page -->

### Training time and memory

The timer covered batch transfers, forward and backward passes and optimizer updates. Synchronizing the GPU before and after each epoch ensured the timer included completed work. Model loading, validation and testing were excluded. Peak memory refers to the maximum allocated by PyTorch during training. It excludes unused memory reserved by the allocator.

![Figure 3. Total training time and peak allocated GPU memory on a Tesla T4. Both scales start at zero. Each bar represents one run.](../results/figures/resources.png)

Table 2. Resource use over three epochs. Weight size counts only trainable tensor data.

| Method | Time (s) | Peak GPU (MiB) | Weight size (MiB) |
|---|---:|---:|---:|
| Head only | 43.50 | 345.96 | 2.48 |
| LoRA, rank 4 | 93.22 | 796.87 | 2.76 |
| LoRA, rank 8 | 93.58 | 798.09 | 3.04 |
| LoRA, rank 16 | 92.40 | 800.53 | 3.60 |
| Full fine-tuning | 141.31 | 1,432.67 | 255.63 |

## 7. Discussion

Rank 8 correctly classified 2,750 queries, 18 fewer than full fine-tuning. The accuracy gap was 0.58 percentage points. Training took 33.78% less time and peak memory fell by 44.29%. Increasing the rank narrowed the accuracy gap slightly.

Rank 16 finished 48.92 seconds sooner than full fine-tuning and used 632.14 MiB less peak memory. Its test accuracy was lower by 0.49 percentage points. Why did a 98.59% drop in trainable parameters save only 44.12% of peak memory?

The rank-16 model trained only 1.41% as many parameters as full fine-tuning but still used 55.88% of its peak memory. Freezing a weight removes the need to store its gradient and optimizer state. The forward pass still uses that weight, and training the adapters requires intermediate values for backpropagation. Similarly, the 3.60 MiB of trainable weights in Table 2 require a shared pretrained encoder to make predictions.

Across ranks, peak memory varied by 3.66 MiB and training time by 1.18 seconds. With one timing per rank, there is little evidence that any of the three ranks is consistently faster.

<!-- page -->

### Limitations

The head-only baseline missed 1,462 test messages, but its validation accuracy rose from 41.06% to 55.34% during the last epoch. It may have benefited from more training. The experiment compares methods under a fixed three-epoch budget. It does not establish the best accuracy each method can reach.

Each configuration ran once with a single random seed. The rank comparison is exploratory. The rank-8 test score was already known when ranks 4 and 16 were run. The three-prediction gap between ranks 8 and 16 is a net difference. Without individual predictions, it is impossible to tell how often the two models disagreed or which banking intents caused the most errors.

A follow-up should select rank and learning rate on validation data, repeat each configuration with several seeds and save predictions for a paired comparison on unseen examples. Biderman et al. [6] found that low-rank updates could preserve prior skills better while learning less on programming and mathematics tasks. This study measured only banking intent classification, so it cannot tell whether the model retained earlier skills.

## 8. Conclusion

In this experiment, LoRA came close to full fine-tuning on both measures of predictive performance. Rank 16 achieved 89.38% accuracy and 89.44% macro F1, compared with 89.87% on both measures for full fine-tuning. It cut training time by about a third and peak allocated memory by about 44%.

The most consequential choice was whether to adapt attention at all. Even rank 4 came within 1.43 percentage points of full fine-tuning. Rank 8 is a reasonable starting point when storing many adapters, since doubling the rank improved accuracy by just 0.10 percentage points in this run. Full fine-tuning had the highest observed accuracy. Repeated trials would be needed to establish whether the small gaps persist.

### Code and data

[https://github.com/FadiKuttab/lora-vs-full-finetuning](https://github.com/FadiKuttab/lora-vs-full-finetuning)

## References

[1] Casanueva, I. et al. (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/). NLP4ConvAI, 38-45.

[2] Sanh, V. et al. (2019). [DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108). arXiv:1910.01108.

[3] Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS 30. arXiv:1706.03762.

[4] Hu, E. J. et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR. arXiv:2106.09685.

[5] Kalajdzievski, D. (2023). [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732). arXiv:2312.03732.

[6] Biderman, D. et al. (2024). [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673). arXiv:2405.09673.

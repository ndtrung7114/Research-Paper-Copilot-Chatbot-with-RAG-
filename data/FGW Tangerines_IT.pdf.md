## Leveraging Vision-Language Models and Large Language Models for Enhanced Facial Expression Recognition

Nguyen Duc Trung, Huynh Tuan Minh, Nguyen Thanh Hung, Hong-Quan Do* FPT Greenwich University, Hanoi Campus, Vietnam { trungndgch220848, minhhtgch230186, hungntgch220055 } @fpt.edu.vn, and quandh13@fe.edu.vn

## Abstract

Facial Expression Recognition (FER) has traditionally relied on visual feature extraction, yet recent research demonstrates that semantic understanding of emotion-expression relationships is crucial for robust performance. In this work, we propose MAVL-FER, a novel framework that integrates Vision-Language Models (VLMs) and Large Language Models (LLMs) through a multi-adapter architecture to enhance FER performance across diverse scenarios. Within this framework, LLMs provide semantic reasoning and language-based interpretation to enrich label representations while VLMs are employed not only to extract robust facial features but also to model the temporal progression of expressions in video sequences and incorporate the enriched labels produced by the LLMs. This synergistic integration enables MAVL-FER to achieve significant performance gains on diverse evaluation scenarios, including static image datasets (RAF-DB) and dynamic video datasets (DFEW), substantially outperforming traditional deep learning methods while remaining competitive with other state-of-the-art methods.

## Index Terms

Action Unit; Facial Expression Recognition; Large Language Models; Multi Adapter; Vision Language Models.

## I. INTRODUCTION

Facial expressions act as a fundamental avenue for non-verbal communication, transmitting a broad spectrum of emotional and mental states. In Facial Expression Recognition (FER), the procedure generally involves taking input from static images or video sequences, then identifying faces and categorizing them into one of seven core emotional groups: anger, disgust, fear, happiness, neutrality, sadness, and surprise. Implementing automation in this process via FER systems holds considerable promise for various fields, such as human-computer interaction (HCI), driver observation, psychological assessment, and dynamic educational settings.

Advancements in deep learning, particularly through Convolutional Neural Networks (CNNs) [1], have markedly enhanced FER by autonomously pulling intricate features from static facial images, eclipsing older manual techniques on widelyused datasets. Popular frameworks like ResNet [2], which employs skip connections to support deeper architectures, and VGGNet [3], characterized by its layered small convolutional filters, are frequently utilized in FER applications. Techniques like self-distillation have elevated performance further by enabling models to polish their own outputs. More recently, Vision Transformers (ViTs) [4] have risen as powerful contenders, using attention mechanisms to grasp global spatial connections. In the realm of video-based FER, approaches leveraging Recurrent Neural Networks (notably LSTMs) and Transformer-based designs [1] have improved the learning of spatio-temporal features.

Nevertheless, despite these technological strides, current FER systems encounter difficulties in uncontrolled real-world scenarios. Challenges include vulnerability to changes in head positioning, lighting variations, partial blockages, and the subtle nature of some expressions [5]. Overcoming these hurdles requires bolstering the flexibility and robustness of FER systems to perform consistently across varied and unpredictable conditions. As a result, two key research paths have surfaced to tackle these issues:

- Building large-scale models trained on expansive datasets: This approach, while potentially effective, requires extensive labeled data, which can be costly and prone to human annotation bias [6].
- Leveraging pre-trained models such as Large Language Models (LLMs) and Vision-Language Models (VLMs) with the multi-adapter framework: This alternative offers greater scalability. Recent advances in VLMs, such as CLIP [7], have demonstrated strong capabilities in understanding visual content and aligning it with textual descriptions. Building on the strengths of pre-trained CLIP models, CLIP-Adapter [8] introduced a multi-adapter strategy to improve performance on downstream tasks. In addition to VLMs, LLMs have shown the ability to provide rich semantic context, which can further support the interpretation of complex or subtle facial expressions [5]. Motivated by these advances, the combination of VLMs and LLMs, when unified through a multi-adapter framework, can allow the model to retain the frozen pre-trained weights of both VLMs and LLMs, while facilitating effective adaptation to the downstream FER task.

*Corresponding author: Hong-Quan Do (email: quandh13@fe.edu.vn)

Although the second approach has shown outstanding performance in applications such as VQA and image captioning, its application to FER remains largely underexplored. Our study aims to address that gap by introducing an enhanced CLIPAdapter framework for FER, called MAVL-FER. Our MAVL-FER leverages the CLIP-Adapter architecture with fine-grained visual understanding capabilities of VLMs and the reasoning strengths of LLMs, to improve the robustness and adaptability of FER systems.

This work is motivated by the critical need to bridge the gap between visual pattern recognition and semantic understanding in facial expression analysis. We argue that a paradigm shift from purely visual approaches to semantically-aware expression interpretation is essential for developing robust FER systems capable of handling the complexity and variability of human emotional expression in diverse real-world contexts. To address these challenges, we make the following key contributions:

- First, we introduce MAVL-FER, a multi-adapter framework that integrates Vision-Language Models with Large Language Models to enable semantically-aware facial expression recognition, shifting from purely visual pattern matching to semantic interpretation.
- Second, we demonstrate MAVL-FER's effectiveness across both static (RAF-DB) and dynamic (DFEW) datasets, validating the approach's generalizability.

To determine the efficiency of MAVL-FER, we use two benchmark datasets: RAF-DB [9], a publicly available dataset consisting of static, non-contextual facial images, and DFEW [10], a private dataset comprising video clips with rich contextual information. These datasets collectively represent both controlled and real-world conditions for facial expression recognition. Our experiments indicate that MAVL-FER reliably exceeds the performance of standard deep learning approaches and holds its own against cutting-edge techniques, proving its strength in both static and dynamic, context-sensitive situations.

This paper continues with the following structure: Section II reviews related work in FER with the applications of VLMs and LLMs. Section III introduces the proposed methodology, including the architecture and the integration of VLMs and LLMs. Section IV presents the experimental setup and reports the results on benchmark datasets. Section V concludes the paper with a summary of key findings and potential future directions. Finally, Section VI provides an appendix containing example prompts used for VLM and LLM modules along with their generated outputs.

## II. RELATED WORKS

Convolutional neural networks (CNNs), or deep convolutional neural networks (DCNN) [11], have achieved impressive performance across numerous computer vision applications, such as image classification [12] and FER [2]. Originally introduced in the late 1980s, CNNs are well-suited for processing grid-like data such as images due to their hierarchical feature extraction capabilities. A typical DCNN architecture includes multiple convolutional layers, pooling operations, and fully connected layers. Over time, numerous DCNN architectures have been proposed and refined to tackle FER more effectively. [13] proposed an ensemble of CNNs for facial expression recognition, incorporating data augmentation during both training and testing to enhance performance. Their method employs a weighted averaging strategy with learned weights to fuse ensemble predictions. This approach achieved competitive results, securing second place in Emotion Recognition in the Wild Challenge (EmotiW) 2015 [14]. Additionally, several other deep learning architectures have made notable contributions to facial expression recognition, including well-known models such as Inception [15], Residual Neural Networks (ResNet) [12], and ResNet18-Lite [16]. Inspired by self-distillation frameworks, ResNet18-Lite introduces a multi-branch architecture that integrates Distillation Blocks within its shallow branches. This design enhances performance on FER tasks while enabling flexible branch selection during inference.

Although static image-based methods perform well, they often miss the temporal dynamics and subtle changes in facial expressions over time. To address this, researchers have turned to video-based Facial Expression Recognition (FER), which uses temporal context to boost accuracy. For example, [17] combines convolutional layers for extracting spatial features with long short-term memory (LSTM) units to model temporal relationships across video frames. Recently, transformer-based architectures have gained prominence in video-based FER for their ability to model global contextual information. The work by [18], for example, employs a Vision Transformer (ViT) backbone to learn robust spatiotemporal representations of facial expressions in videos.

However, CNN-LSTM approaches may falter with long-range dependencies, and while transformer-based models excel at global attention, they are computationally demanding and need large training datasets to perform effectively. To tackle these issues, researchers have increasingly adopted Vision-Language Models (VLMs) for their versatility and strong performance across various tasks [19]. These models derive a shared feature space linking visual content with descriptive language. OpenAI's CLIP, a leading VLM, was trained on around 400 million image-text pairs and has up to 428 million parameters [7]. It processes a picture alongside a text query, calculating similarity scores to match the image with best-matching description. Recent studies, such as DFER-CLIP [20], have adapted CLIP for FER by adding a transformer-based temporal module to improve temporal modeling. However, this method is computationally costly, requiring fine-tuning of CLIP's entire visual encoder, which involves approximately 90 million trainable parameters.

Fig. 1. Comparision of Zero-shot CLIP and CLIP-Adapter architecture [8]


**Image Summary:**
The figure presents a comparison between two models, CoOp and CLIP-Adapter, which are designed for a specific task in the field of Artificial Intelligence, likely related to multimodal learning (e.g., text-image processing). 

**Main Purpose and Overall Structure:**
- The main purpose of the figure is to illustrate and compare the architecture and efficiency of CoOp and CLIP-Adapter.
- Both models take an image and text as input and are structured around a **text encoder** and a **visual encoder/adapter**. 
- The overall structure involves the flow from input (image and text) through encoders/adapters to a prediction output.

**Key Components and Interactions:**
- **CoOp:** 
  - Uses a **text encoder** and a **visual encoder**.
  - The visual and text encoders are directly involved in generating a prediction.
  - All components are learnable (no frozen parameters shown).
- **CLIP-Adapter:**
  - Employs a **text adapter** and a **visual adapter** on top of a frozen **text encoder** and **visual encoder**.
  - The adapters are learnable, while the encoders are frozen.
  - Prediction is made through the adapters and involves gradient backpropagation.

**Special Innovations or Unique Design Choices:**
- **Efficiency:** CLIP-Adapter shows a significant reduction in GPU memory usage (from 7193 MB to 2227 MB) and training time (from 14 hours 40 minutes to 50 minutes) compared to CoOp.
- **Adapter-based Architecture:** CLIP-Adapter innovates by using lightweight adapters on top of pre-trained and frozen encoders, offering a more efficient and possibly effective alternative to training the entire encoder as in CoOp.

**Data Flow and Process:**
- Both models follow a similar process flow: input (text and image) to encoders/adapters, then to prediction.
- A key difference lies in how parameters are updated: CoOp directly updates encoder parameters, while CLIP-Adapter updates through adapters, keeping encoders frozen.


To overcome the need to fine-tune the entire CLIP encoders, adapter learning has emerged as an efficient alternative by inserting small trainable modules-known as adapters-into a frozen pre-trained model. These adapters typically consist of lightweight neural layers that are placed between the layers of the transformer. During training, only the adapter parameters are updated while the backbone remains unchanged, allowing the model to adapt to new tasks with minimal additional parameters and significantly reduced computational overhead. This strategy not only preserves the generalization ability of large pre-trained models but also makes task-specific fine-tuning more accessible and scalable. While integrating adapters with VLM and LLM has gained popularity in many image classification tasks [8], its application to FER remains limited, highlighting a pressing need for more effective and efficient FER-specific adaptations.

## III. MATERIALS AND METHODS

## A. Overall Architecture

Our proposed method, MAVL-FER, leverages the pre-trained CLIP model in conjunction with trainable adapters to efficiently classify seven basic emotions: angry, disgust, fear, happy, neutral, sad, and surprise. Specifically, our model comprises three branches, each designed to fulfill a distinct role within the framework, as detailed below.

Fig. 2. Overall Architecture of MAVL-FER.


**Image Summary:**
The figure illustrates a multimodal model architecture designed for a specific task, likely involving video and text processing. 

**Main Purpose and Overall Structure:**
The main purpose of the figure is to address the problem of integrating visual and textual information for a specific task, possibly action recognition or video-text retrieval. The overall structure consists of three main branches: Text Encoder Branch, Context Encoder Branch, and Visual Encoder Branch, which process text input, visual input (video frames), and context information, respectively.

**Key Components and Interactions:**
* **Text Encoder Branch:** This branch takes text input and consists of a tokenizer, CLIP text encoder, and adapter. It produces textual embedding.
* **Context Encoder Branch:** This branch processes visual input through a VLM (Vision-Language Model), tokenizer, CLIP text encoder, and adapter, generating context embedding.
* **Visual Encoder Branch:** This branch handles visual input (video frames) through a backbone, embedding, CLIP projector, and adapter, producing visual embedding.
* The outputs from the three branches are combined to form a joint context-visual embedding, which is then used for similarity calculation and label prediction.

**Special Innovations and Unique Design Choices:**
* The use of adapters in each branch suggests a focus on efficient and flexible processing.
* The incorporation of CLIP (Contrastive Language-Image Pre-training) components in both text and visual branches indicates an effort to leverage pre-trained models for improved performance.
* The architecture allows for the fusion of textual, visual, and context information, enabling a more comprehensive understanding of the input data. 
* The model architecture includes trainable, frozen, and residual connection components, indicating a sophisticated approach to model optimization and feature learning.


- Text Encoder Branch. To enhance the textual modality, each emotion label is replaced with a descriptive prompt generated by LLM, focusing on relevant Facial Action Coding System (FACS) Action Units (AUs). For example, the label Surprise is represented as: 'AU1 (inner brow raiser), AU2 (outer brow raiser), AU5 (upper lid raiser), AU26 (jaw drop).' These descriptions are tokenized using the CLIP tokenizer and encoded using CLIP's text encoder. The encoder remains frozen during training, while a lightweight, trainable text adapter is inserted to enable efficient task-specific adaptation. This design allows the model to leverage rich semantic cues in the label descriptions while preserving the generalization capabilities of the pre-trained CLIP model. The final text feature f t final combines the original CLIP embedding f t original with the adapted embedding f t adapter :

$$f _ { f i n a l } ^ { t } = \beta \cdot f _ { d a p t e r } ^ { t } + ( 1 - \beta ) \cdot f _ { o r i g i n a l } ^ { t } ,$$

where f t denotes the textual feature embeddings, with the subscripts adapter and original indicating whether the features are processed by the adapter module or from the frozen CLIP backbone. β is a hyperparameter controlling the contribution of adapted features.

- Visual Encoder Branch. We utilize a CLIP visual encoder to extract visual features from both static images and videos. For static images (RAF-DB), input RGB images are resized to 224 × 224 , normalized, and preprocessed using the standard CLIP processor before being passed through the CLIP's visual encoder to obtain a feature embedding corresponding to the [CLS] token. For video samples (DFEW), we sample up to 16 RGB frames of size 224 × 224 , which are preprocessed in the same manner. Each frame is independently encoded to yield a sequence of 16 frame embeddings; when fewer than 16 frames are available, zero-padding is applied along with a validity mask to track actual frame counts. The adapted frame embeddings are then aggregated via mean pooling (guided by the validity mask) to produce a single video representation that captures temporal dynamics:

$$f _ { v i d e o } ^ { v } = \frac { \sum _ { i = 1 } ^ { N } m _ { i } \cdot f _ { i } ^ { v } } { \sum _ { i = 1 } ^ { N } m _ { i } } ,$$

where f v i denotes the feature of the i -th frame encoded by CLIP's visual encoder, m i ∈ { 0 , 1 } denotes a binary mask (1 for valid, 0 for padded frames), and N denotes the total number of frames (up to 16). To enable task-specific adaptation while preserving the pre-trained visual semantics, we incorporate a lightweight visual adapter module on the visual encoder. The final visual feature f v final combines the original CLIP embedding f v original with the adapted embedding f v adapter :

$$f _ { f i n a l } ^ { v } = \alpha \cdot f _ { s d a p t e r } ^ { v } + ( 1 - \alpha ) \cdot f _ { o r i g i n a l } ^ { v } ,$$

where f v denotes the visual feature embeddings, with the subscripts adapter and original indicating whether the features are processed by the adapter module or from the frozen CLIP backbone. α is a hyperparameter controlling the contribution of adapted features.

- Context Encoder Branch. To complement the enriched semantic descriptions introduced in the label embeddings, we incorporate a third branch designed to enhance semantic alignment by providing scene- or situation-specific context on the visual side. We use a VLM to generate contextual descriptions for each image or video, capturing relevant environmental and situational cues. These textual prompts are encoded using a dedicated CLIP text encoder-identical in architecture to the one used in the Text Encoder Branch. The resulting context embeddings are concatenated with visual features, with normalization applied before and after fusion:

$$f ^ { c o n b i n e d } = \text {Concat} ( f ^ { c o n t e x t } , f _ { f i n a l } ^ { v } ) ,$$

where f context represents the context embedding. Both features are layer-normalized prior to concatenation to ensure scale compatibility. The combined feature f combined is then passed through a linear projection layer to align its dimensionality with that of the final text feature f t final , enabling effective cross-modal similarity computation.

Classification is performed by computing cosine similarity between the fused visual-contextual representations and the enriched label representations under a contrastive learning objective. Because cosine similarity scores aren't naturally probabilistic, we employ a cross-entropy loss that applies a softmax over the scores-transforming them into a normalized probability distribution. This encourages the model to learn accurate class probabilities and enhances overall classification stability. The loss function is:

$$\mathcal { L } = - \sum _ { i = 1 } ^ { B } \log \frac { \exp \left ( \cos ( \mathbf f _ { i } ^ { c o m b i n e d } , \mathbf f _ { y _ { i } } ^ { t } ) / \tau \right ) } { \sum _ { j = 1 } ^ { C } \exp \left ( \cos ( \mathbf f _ { i } ^ { c o m b i n e d } , \mathbf f _ { j } ^ { t } ) / \tau \right ) } ,$$

where cos( f combined i , f t y i ) denotes the cosine similarity between the combined visual-contextual embedding of the i -th sample and the textual embedding of its ground truth emotion class y i , B is the batch size, C is the number of emotion classes, and τ is the learnable temperature parameter controlling the sharpness of the softmax distribution.

## B. Adapter Module

To enable parameter-efficient fine-tuning while preserving the core knowledge encoded in the pre-trained CLIP model, we incorporate lightweight adapter modules into both the visual and textual branches of our framework. These adapters serve as task-specific refinement components that allow the model to adapt to FER tasks without modifying the large-scale frozen backbone.

Fig. 3. Structure of the adapter module, which adopts a bottleneck architecture comprising a down-projection, ReLU activation, up-projection, and a second ReLU, inspired by [8]. A residual connection with scaling factor integrates the adapted features with the original input.


**Image Summary:**
The figure depicts the architecture of an **Adapter Module**, which is a component designed to be integrated into a larger model, likely a transformer-based model given the presence of **LayerNorm**. 

* **Main Purpose**: The Adapter Module addresses the problem of efficiently adapting or fine-tuning large pre-trained models for specific tasks by injecting a lightweight, task-specific module.
* **Overall Structure**: The module consists of a sequence of layers starting with a **Down projection** (red), followed by two **ReLU** activation functions (orange), and ending with an **Up projection** (green). The input and output of the adapter module are connected in parallel with a residual connection, which passes through a **LayerNorm** (gray).
* **Key Components**: 
  - **Down projection**: Reduces the dimensionality of the input.
  - **ReLU**: Applies a rectified linear unit activation function twice.
  - **Up projection**: Increases the dimensionality back to the original or a desired output size.
* **Interactions or Data Flow**: The input to the Adapter Module is first normalized by **LayerNorm**. It then flows through the down projection, two ReLU activations, and the up projection sequentially. The output of the adapter is combined with the input (or its normalized version) through a residual connection.
* **Special Innovations or Unique Design Choices**: The use of a down projection followed by an up projection with ReLU activations in between allows for efficient adaptation with a reduced number of parameters. This design enables the adapter to learn task-specific transformations without requiring full retraining of the large pre-trained model.


In the following, we describe the architecture of the visual and text adapters in detail.

- Visual Adapter. We use a two-layer multilayer perceptron (MLP) to refine image and frame embeddings using a bottleneck structure: a down-projection (Linear: 768 → 192 ), followed by ReLU activation, and an up-projection (Linear: 192 → 768 ), followed by another ReLU. This design has a reduction factor of 4 and approximately 295.7K parameters. A residual connection with scaling factor α merges the adapted and original features.
- Text Adapter. Sharing the same architecture and parameter count, the text adapter refines both enriched emotion descriptions and Qwen-generated contextual embeddings. A residual connection with scaling factor β is similarly applied.

Overall, the adapter design allows effective adaptation with minimal overhead-introducing approximately 0.6M trainable parameters.

## IV. EXPERIMENTS

## A. Datasets

We evaluated the proposed MAVL-FER using public static images datasets: RAF-DB and private video dataset: DFEW

- RAF-DB : a real-world affective facial expression database [9] consisting of 29,672 RGB facial images at 100 x 100 pixel resolution. The dataset comprises two distinct subsets: a single-label portion covering seven basic emotions, and a dual-label portion spanning twelve emotion categories. For our study, we utilized the single-label portion, which contains 12,271 training samples and 3,068 testing samples.
- DFEW : The DFEW [10] dataset represents a comprehensive in-the-wild collection introduced in 2020, featuring video sequences with dynamic facial expressions. These video sequences were gathered from more than 1,500 films across the globe, encompassing diverse challenging conditions including extreme lighting variations, partial occlusions, and varying head orientations. Additionally, professional annotators labeled each video in DFEW ten times under expert supervision, categorizing them into one of seven fundamental expressions: happy, sad, neutral, angry, surprise, disgust, and fear. The DFEW dataset comprises 11,697 clips (after removing 362 clips with undetectable faces from the original 12,059 single-labeled clips). The complete sample set has been divided into five equal, non-overlapping segments for 5-fold cross-validation. Within each fold (fd1 through fd5), one segment serves as the test set while the remaining segments

constitute the training set. Finally, evaluation metrics are calculated by comparing all predicted labels against the ground truth annotations..

Fig. 4. Samples from the RAF-DB [9] dataset (top) and the DFEW [10] dataset (bottom).


**Image Summary:**
The figure presents two datasets used in facial expression recognition research: **RAF-DB Dataset** and **DFEW Dataset**.

* The **RAF-DB Dataset** appears to be a collection of static images of faces, showcasing seven distinct emotions: 
  * **Anger**, **Disgust**, **Fear**, **Happiness**, **Sadness**, **Surprise**, and **Neutral**. 
  * There are 14 images displayed, with 2 images per emotion, likely representing different individuals or variations of each emotional state.

* The **DFEW Dataset** seems to be a more extensive and dynamic dataset, comprising:
  * A large grid of images or video frames, possibly depicting people in various environments and with different facial expressions.
  * The presence of what appears to be a video player interface (e.g., play button) suggests that this dataset might include video sequences or dynamic content.

Overall, the figure highlights the diversity and complexity of the datasets used in facial expression recognition research, with the RAF-DB Dataset focusing on static images and the DFEW Dataset potentially incorporating dynamic and contextual information.


## B. Implementation Details

We train our model using the Adam optimizer with a learning rate of 3 × 10 -4 and a Cosine Annealing learning rate scheduler. The adapters are trained for 10 epochs with a batch size of 16. We set the residual scaling factors α and β to 0.2 to ensure a balanced contribution between the original frozen features and the adapted representations, while the initial temperature τ is set to 0.01. We conduct most experiments on an NVIDIA P100 GPU.

We use Vision Transformer Large (ViT-L/14) [7] as the visual backbone (visual encoder) and the 24-layer Transformer as the classifier weight generator (textual encoder). The hidden dimension of the adapter module is set to 192, which is a quarter of the 768-dimensional embeddings. For generated contextual information, we use Qwen-VL-3B-Instruct [21], and for enriching label descriptions, we use Gemma-3 [22] as LLM for text generation.

## C. Evaluation Metrics

RAF-DB: To assess the performance of our proposed approach, we utilized overall accuracy as the primary evaluation measure. This metric is calculated by computing the ratio of correctly classified instances to the total number of instances in the dataset. The mathematical expression is presented as:

$$0 \text { overall Accuracy} = \frac { T P + T N } { T P + T N + F P + F N } ,$$

where TP, TN, FP, and FN represent correctly identified positives, correctly identified negatives, incorrectly identified positives, and incorrectly identified negatives, respectively.

DFEW: Consistent with previous methods [10] [23], we use Unweighted Average Recall (UAR) and Weighted Average Recall (WAR) as evaluation metrics.

- Unweighted Average Recall (UAR): This is the average of the recall values computed independently for each class, without considering class imbalance:

$$U R = \frac { 1 } { C } \sum _ { i = 1 } ^ { C } \frac { T P _ { i } } { T P _ { i } + F N _ { i } } ,$$

where C is the total number of classes, and TP i and FN i represent the true positives and false negatives for class i .

- Weighted Average Recall (WAR): This corresponds to the overall accuracy, weighted by the number of samples in each class:

$$W A R = \frac { \sum _ { i = 1 } ^ { C } T P _ { i } } { \sum _ { i = 1 } ^ { C } ( T P _ { i } + F N _ { i } ) }$$

## D. Results and Evaluation

To initially demonstrate the efficacy of our proposed MAVL-FER approach, we performed evaluations on the RAF-DB dataset-a widely adopted benchmark for static facial expression recognition. Table I presents the performance results in terms of overall classification accuracy. Our approach attains an accuracy of 88.04%, surpassing existing state-of-the-art methods while employing considerably fewer trainable parameters.

Notably, despite relying on only 1.7 million tunable parameters, our MAVL-FER surpasses strong baselines such as SCN [24] and DACL [25], which typically have to train more parameters.

TABLE I COMPARISON OF METHODS ON THE RAF-DB DATASET USING OVERALL ACCURACY.

| Method                     | Backbone      | Tunable Param (M)   |   Accuracy (%) |
|----------------------------|---------------|---------------------|----------------|
| gACNN (AAAI'18) [26]       | ResNet-50     | 23.5                |          85.1  |
| MT-ArcVGG (ArXiv'19) [27]  | -             | -                   |          76    |
| RAN (ArXiv'19) [28]        | ResNet-18     | -                   |          86.9  |
| SCN (CVPR'20) [24]         | ResNet-18     | 11.2                |          87    |
| DLN (CVPR'21) [29]         | -             | -                   |          86.4  |
| DACL (ICCV'21) [25]        | ResNet-18     | 11.2                |          87.8  |
| MixAugment (ArXiv'22) [30] | -             | -                   |          87.54 |
| C-EXPR-NET (CVPR'23) [31]  | -             | -                   |          87.5  |
| C MT PSR (ArXiv'24) [32]   | -             | -                   |          84.8  |
| MAVL-FER (Ours)            | CLIP-ViT-L/14 | 1.77                |          88.04 |

To further evaluate the effectiveness of our method, particularly in scenarios involving contextual information, we conduct experiments on the DFEW dataset-a private, in-the-wild video dataset that includes rich contextual cues. Table II presents a comprehensive comparison of recent methods evaluated on the DFEW dataset, with performance measured using two metrics: UAR and WAR. The table includes a diverse range of model architectures, such as CNN-transformer designs and CLIP-based frameworks. Where available, we also report the number of tunable parameters to provide insight into model efficiency. The UAR and WAR results for each method are directly taken from the accuracy values reported in their original publications, ensuring a fair and consistent basis for comparison.

Our method, MAVL-FER, achieves state-of-the-art performance with a UAR of 62.30 and a WAR of 72.95, surpassing all prior approaches across both metrics. Notably, despite using a lightweight adapter design with only 1.77 million tunable parameters-substantially fewer than full fine-tuning approaches such as DFER-CLIP (90M) or CLIPER (88M)-our method delivers superior accuracy. This underscores the effectiveness of our parameter-efficient tuning strategy, which harnesses the powerful representations of the CLIP-ViT-L/14 backbone, enriched with contextual information and augmented labels-all while avoiding the computational overhead associated with full end-to-end fine-tuning.

TABLE II COMPARISON OF METHODS ON THE DFEW DATASET. METRICS INCLUDE UNWEIGHTED AVERAGE RECALL (UAR) AND WEIGHTED AVERAGE RECALL (WAR).

| Method                     | Backbone        | Tunable Param (M)   |   UAR |   WAR |
|----------------------------|-----------------|---------------------|-------|-------|
| EC-STFL (MM'20) [10]       | C3D/P3D         | 78                  | 45.35 | 56.51 |
| Former-DFER (MM'21) [23]   | Transformer     | 18                  | 53.69 | 65.7  |
| CEFLNet (IS'22) [33]       | ResNet-18       | 13                  | 51.14 | 65.35 |
| NR-DFERNet (ArXiv'22) [34] | CNN-Transformer | -                   | 54.21 | 68.19 |
| DPCNet (MM'22) [35]        | ResNet-50       | -                   | 57.11 | 66.32 |
| EST (PR'23) [36]           | ResNet-18       | 43                  | 53.94 | 65.85 |
| IAL (AAAI'23) [37]         | ResNet-18       | 19                  | 55.71 | 69.24 |
| AEN (CVPRW'23) [38]        | ResNet-18       | -                   | 56.66 | 69.37 |
| Dual-STI (IS'24) [39]      | ResNet-18       | -                   | 56.89 | 68.29 |
| DFER-CLIP (BMVC'23) [20]   | CLIP-ViT-B/32   | 90                  | 59.61 | 71.25 |
| CLIPER (ICME'24) [40]      | CLIP-ViT-B/16   | 88                  | 57.56 | 70.84 |
| EmoCLIP (FG'24) [41]       | CLIP-ViT-B/32   | -                   | 58.04 | 62.12 |
| DFLM (ICSP'24) [42]        | CLIP-ViT-B/32   | -                   | 59.77 | 71.4  |
| MAVL-FER (Ours)            | CLIP-ViT-L/14   | 1.77                | 62.3  | 72.95 |

The results clearly demonstrate that MAVL-FER has strong results while having fewer tunable parameters. Figure 5 illustrates the trade-off between the number of tunable parameters and performance across different methods. Our approach achieves superior performance while requiring significantly fewer parameters than competing methods.

## Accuracy Comparison Across Tunable Parameters

Fig. 5. Performance comparison of different methods showing the trade-off between model complexity (number of tunable parameters) and accuracy (WAR on DFEW). Point sizes are scaled by the number of tunable parameters. MAVL-FER achieves the highest accuracy with the fewest parameters, demonstrating superior parameter efficiency.


**Image Summary:**
**Summary of the Figure**

The figure presents a scatter plot comparing the performance of various models in terms of their War on DFW (%) and the number of tunable parameters (in millions). 

* **Purpose**: The plot addresses the trade-off between model performance and size, specifically for few-shot learning or domain adaptation tasks.
* **Data Points and Models**: 
  - Each data point represents a model, labeled as follows: MAVL-PER (Ours), IAL, CEFLNet, Former-DFER, EST, EC-STFL, CLIPER, and DFER-CLIP.
  - The models' performance is plotted against the number of tunable parameters, ranging from 0 to 100 million.
* **Model Size Representation**: 
  - The size of each data point corresponds to the model size, categorized as 5M, 10M, 25M, 75M, and 100M, as indicated by the legend.
* **Key Observations**:
  - MAVL-PER (Ours) achieves a high War on DFW (%) with a relatively low number of tunable parameters.
  - CLIPER and DFER-CLIP have a large number of tunable parameters (> 75M) and show high performance.
  - EC-STFL has a large number of tunable parameters but lower performance compared to others.
* **Innovation or Design Choice**:
  - The plot implies that MAVL-PER offers a favorable balance between performance and model size, suggesting a potentially efficient design for tasks like DFW. 
  - The comparison highlights the trade-offs between model size and performance across different approaches, possibly guiding the selection of models based on specific application constraints.


The superior performance of MAVL-FER with significantly fewer trainable parameters stems from our strategic adapter design, which selectively tunes only critical components while preserving the rich pre-trained representations of CLIP-ViTL/14. Unlike full fine-tuning approaches such as DFER-CLIP and CLIPER, our method achieves 4.51% and 8.24% higher UAR respectively, while using 98.0% fewer trainable parameters (1.77M vs 88-90M). This targeted approach avoids parameter redundancy inherent in full fine-tuning, where many updated parameters may not contribute meaningfully to the downstream task. Compared to CNN-based methods like EC-STFL, our approach delivers 37.35% higher UAR and 29.13% higher WAR while using 97.7% fewer parameters, demonstrating that strategic parameter utilization through adaptation rather than full model retraining achieves superior results while maintaining computational efficiency. These results establish our proposed method - MAVL-FER, as a new state-of-the-art method for facial expression recognition, offering an optimal balance between performance and efficiency in training.

## V. CONCLUSIONS

This work presented MAVL-FER, a multi-adapter framework that effectively combines Vision-Language Models and Large Language Models for semantically-aware facial expression recognition. Our approach delivers competitive results on standard benchmarks-88.04% accuracy on RAF-DB and 62.30 UAR/72.95 WAR on DFEW-while requiring only 1.7 million tunable parameters, representing a 50-fold reduction compared to existing methods. By employing dual language models, the framework successfully bridges the semantic gap between visual facial patterns and linguistic emotion understanding, overcoming key limitations of conventional FER approaches.

However, the framework exhibits notable sensitivity to prompt engineering across both VLM and LLM components. Performance depends heavily on carefully crafted prompts that guide the models' emotional reasoning processes, introducing a requirement for specialized prompt design expertise. Additionally, while the framework's dependence on pre-trained model quality represents a limitation, it also suggests promising avenues for improvement as foundation models continue to advance.

Looking forward, extending this framework to multi-person emotion recognition scenarios represents a particularly promising direction. Such developments could fundamentally transform emotion understanding in complex, real-world environments where multiple individuals interact simultaneously, opening new possibilities for applications in social computing, human-computer interaction, and behavioral analysis.

## DECLARATIONS

The full article has been successfully submitted to the Int. J. of Signal and Imaging Systems Engineering (ISI - Q3), titled: 'A Multi-Adapter Architecture Leveraging Vision-Language Models for Facial Expression Recognition'

## REFERENCES

- [1] E. Barsoum, C. Zhang, C. C. Ferrer, and Z. Zhang, 'Training deep networks for facial expression recognition with crowd-sourced label distribution,' 2016. [Online]. Available: https://arxiv.org/abs/1608.01041
- [2] B. Li and D. Lima, 'Facial expression recognition via resnet-50,' International Journal of Cognitive Computing in Engineering , vol. 2, pp. 57-64, 2021. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S2666307421000073
- [3] H. Jun, L. Shuai, S. Jinming, L. Yue, W. Jingwei, and J. Peng, 'Facial expression recognition based on vggnet convolutional neural network,' in 2018 Chinese Automation Congress (CAC) , 2018, pp. 4146-4151.
- [4] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby, 'An image is worth 16x16 words: Transformers for image recognition at scale,' 2021. [Online]. Available: https://arxiv.org/abs/2010.11929
- [5] A. Xenos, N. M. Foteinopoulou, I. Ntinou, I. Patras, and G. Tzimiropoulos, 'Vllms provide better context for emotion understanding through common sense reasoning,' 2024. [Online]. Available: https://arxiv.org/abs/2404.07078
- [6] Y. Chen and J. Joo, 'Understanding and mitigating annotation bias in facial expression recognition,' 2021. [Online]. Available: https: //arxiv.org/abs/2108.08504
- [7] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever, 'Learning transferable visual models from natural language supervision,' in Proceedings of the International Conference on Machine Learning (ICML) , 2021, pp. 8748-8763.
- [8] P. Gao, S. Geng, R. Zhang, T. Ma, R. Fang, Y. Zhang, H. Li, and Y. Qiao, 'Clip-adapter: Better vision-language models with feature adapters,' 2025. [Online]. Available: https://arxiv.org/abs/2110.04544
- [9] S. Li and W. Deng, 'Reliable crowdsourcing and deep locality-preserving learning for unconstrained facial expression recognition,' IEEE Transactions on Image Processing , vol. 28, no. 1, pp. 356-370, 2019.
- [10] X. Jiang, Y. Zong, W. Zheng, C. Tang, W. Xia, C. Lu, and J. Liu, 'Dfew: A large-scale database for recognizing dynamic facial expressions in the wild,' 2020. [Online]. Available: https://arxiv.org/abs/2008.05924
- [11] Y. Lecun, L. Bottou, Y. Bengio, and P. Haffner, 'Gradient-based learning applied to document recognition,' Proceedings of the IEEE , vol. 86, no. 11, pp. 2278-2324, 1998.
- [12] K. He, X. Zhang, S. Ren, and J. Sun, 'Deep residual learning for image recognition,' 2015. [Online]. Available: https://arxiv.org/abs/1512.03385
- [13] Z. Yu and C. Zhang, 'Image based static facial expression recognition with multiple deep network learning,' in Proceedings of the 2015 ACM on International Conference on Multimodal Interaction , ser. ICMI '15. New York, NY, USA: Association for Computing Machinery, 2015, p. 435-442. [Online]. Available: https://doi.org/10.1145/2818346.2830595
- [14] A. Dhall, O. Ramana Murthy, R. Goecke, J. Joshi, and T. Gedeon, 'Video and image based emotion recognition challenges in the wild: Emotiw 2015,' in Proceedings of the 2015 ACM on International Conference on Multimodal Interaction , ser. ICMI '15. New York, NY, USA: Association for Computing Machinery, 2015, p. 423-426. [Online]. Available: https://doi.org/10.1145/2818346.2829994
- [15] C. Szegedy, W. Liu, Y. Jia, P. Sermanet, S. Reed, D. Anguelov, D. Erhan, V. Vanhoucke, and A. Rabinovich, 'Going deeper with convolutions,' 2014. [Online]. Available: https://arxiv.org/abs/1409.4842
- [16] H.-Q. Do, N. T. Hung, S.-A. Bui, T. H. A. Duong, and H. T. Minh, 'Enhancing facial expression recognition by self-distillation,' in 2024 18th International Conference on Advanced Computing and Analytics (ACOMPA) , 2024, pp. 139-145.
- [17] A. Hans and S. Rao, 'A cnn-lstm based deep neural networks for facial emotion detection in videos,' INTERNATIONAL JOURNAL OF ADVANCES IN SIGNAL AND IMAGE SCIENCES , vol. 7, pp. 11-20, 03 2021.
- [18] V. Strizhkova, L. M. Ferrari, H. Kachmar, A. Dantcheva, and F. Br´ emond, 'Video representation learning for conversational facial expression recognition guided by multiple view reconstruction,' in 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW) , 2024, pp. 4693-4702.
- [19] K.-Y. Lin, H. Ding, J. Zhou, Y.-M. Tang, Y.-X. Peng, Z. Zhao, C. C. Loy, and W.-S. Zheng, 'Rethinking clip-based video learners in cross-domain open-vocabulary action recognition,' 2024. [Online]. Available: https://arxiv.org/abs/2403.01560
- [20] Z. Zhao and I. Patras, 'Prompting visual-language models for dynamic facial expression recognition,' 2024. [Online]. Available: https: //arxiv.org/abs/2308.13382
- [21] S. Bai, K. Chen, X. Liu, J. Wang, W. Ge, S. Song, K. Dang, P. Wang, S. Wang, J. Tang, H. Zhong, Y. Zhu, M. Yang, Z. Li, J. Wan, P. Wang, W. Ding, Z. Fu, Y. Xu, J. Ye, X. Zhang, T. Xie, Z. Cheng, H. Zhang, Z. Yang, H. Xu, and J. Lin, 'Qwen2.5-vl technical report,' 2025. [Online]. Available: https://arxiv.org/abs/2502.13923
- [22] G. Team, A. Kamath, J. Ferret, S. Pathak, N. Vieillard, and R. Merhej, 'Gemma 3 technical report,' 2025. [Online]. Available: https://arxiv.org/abs/2503.19786
- [23] Z. Zhao and Q. Liu, 'Former-dfer: Dynamic facial expression recognition transformer,' in Proceedings of the 29th ACM International Conference on Multimedia , ser. MM '21. New York, NY, USA: Association for Computing Machinery, 2021, p. 1553-1561. [Online]. Available: https://doi.org/10.1145/3474085.3475292
- [24] K. Wang, X. Peng, J. Yang, S. Lu, and Y. Qiao, 'Suppressing uncertainties for large-scale facial expression recognition,' 2020. [Online]. Available: https://arxiv.org/abs/2002.10392
- [25] A. H. Farzaneh and X. Qi, 'Facial expression recognition in the wild via deep attentive center loss,' in 2021 IEEE Winter Conference on Applications of Computer Vision (WACV) , 2021, pp. 2401-2410.
- [26] Y. Li, J. Zeng, S. Shan, and X. Chen, 'Occlusion aware facial expression recognition using cnn with attention mechanism,' IEEE Transactions on Image Processing , vol. 28, no. 5, pp. 2439-2450, 2019.
- [27] D. Kollias and S. Zafeiriou, 'Expression, affect, action unit recognition: Aff-wild2, multi-task learning and arcface,' 2019. [Online]. Available: https://arxiv.org/abs/1910.04855
- [28] K. Wang, X. Peng, J. Yang, D. Meng, and Y. Qiao, 'Region attention networks for pose and occlusion robust facial expression recognition,' 2019. [Online]. Available: https://arxiv.org/abs/1905.04075
- [29] W. Zhang, X. Ji, K. Chen, Y. Ding, and C. Fan, 'Learning a facial expression embedding disentangled from identity,' in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) , 2021, pp. 6759-6768.
- [30] A. Psaroudakis and D. Kollias, 'Mixaugment &amp; mixup: Augmentation methods for facial expression recognition,' 2022. [Online]. Available: https://arxiv.org/abs/2205.04442
- [31] D. Kollias, 'Multi-label compound expression recognition: C-expr database &amp; network,' in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) , 2023, pp. 5589-5598.
- [32] D. Kollias, V. Sharmanska, and S. Zafeiriou, 'Distribution matching for multi-task learning of classification tasks: a large-scale study on faces &amp; beyond,' 2024. [Online]. Available: https://arxiv.org/abs/2401.01219
- [33] Y. Liu, C. Feng, X. Yuan, L. Zhou, W. Wang, J. Qin, and Z. Luo, 'Clip-aware expressive feature learning for video-based facial expression recognition,' Information Sciences , vol. 598, pp. 182-195, 2022. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S002002552200281X
- [34] H. Li, M. Sui, Z. Zhu, and F. zhao, 'Nr-dfernet: Noise-robust network for dynamic facial expression recognition,' 2022. [Online]. Available: https://arxiv.org/abs/2206.04975
- [35] Y. Wang, Y. Sun, W. Song, S. Gao, Y. Huang, Z. Chen, W. Ge, and W. Zhang, 'Dpcnet: Dual path multi-excitation collaborative network for facial expression representation learning in videos,' in Proceedings of the 30th ACM International Conference on Multimedia , ser. MM '22. New York, NY, USA: Association for Computing Machinery, 2022, p. 101-110. [Online]. Available: https://doi.org/10.1145/3503161.3547865
- [36] Y. Liu, W. Wang, C. Feng, H. Zhang, Z. Chen, and Y. Zhan, 'Expression snippet transformer for robust video-based facial expression recognition,' 2021. [Online]. Available: https://arxiv.org/abs/2109.08409
- [37] H. Li, H. Niu, Z. Zhu, and F. Zhao, 'Intensity-aware loss for dynamic facial expression recognition in the wild,' in Proceedings of the Thirty-Seventh AAAI Conference on Artificial Intelligence and Thirty-Fifth Conference on Innovative Applications of Artificial Intelligence and Thirteenth Symposium on Educational Advances in Artificial Intelligence , ser. AAAI'23/IAAI'23/EAAI'23. AAAI Press, 2023. [Online]. Available: https://doi.org/10.1609/aaai.v37i1.25077
- [38] B. Lee, H. Shin, B. Ku, and H. Ko, 'Frame level emotion guided dynamic facial expression recognition with emotion grouping,' in Proceedings - 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops, CVPRW 2023 , ser. IEEE Computer Society Conference on Computer Vision and Pattern Recognition Workshops. IEEE Computer Society, 2023, pp. 5681-5691, publisher Copyright: © 2023 IEEE.; 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops, CVPRW 2023 ; Conference date: 18-06-2023 Through 22-06-2023.
- [39] M. Li, X. Zhang, C. Fan, T. Liao, and G. Xiao, 'Dual-sti: Dual-path spatial-temporal interaction learning for dynamic facial expression recognition,' Information Sciences , vol. 678, p. 120953, 2024. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S0020025524008673
- [40] H. Li, H. Niu, Z. Zhu, and F. Zhao, 'Cliper: A unified vision-language framework for in-the-wild facial expression recognition,' 2023. [Online]. Available: https://arxiv.org/abs/2303.00193
- [41] N. M. Foteinopoulou and I. Patras, 'Emoclip: A vision-language method for zero-shot video facial expression recognition,' in 2024 IEEE 18th International Conference on Automatic Face and Gesture Recognition (FG) , 2024, pp. 1-10.
- [42] Y. Han and Q. Li, 'Dflm: A dynamic facial-language model based on clip,' 04 2024, pp. 1132-1137.

## APPENDIX: VLM AND LLM PROMPTS WITH RESULTS

This appendix provides supplementary material supporting our emotion recognition framework. It includes the exact prompt templates used the VLM and LLM, and detailed experimental results extending beyond the main paper.

The VLM prompts are designed to extract dominant emotions from 16-frame sequences with structured analysis of facial expressions and contextual cues. The LLM prompts provide systematic context-aware text processing frameworks. Results include performance metrics for different projection configurations, comparative analysis between FRU and CLIP adapters, and detailed experimental setup information to ensure reproducibility.

All results use the DFEW dataset with WAR and UAR evaluation metrics unless otherwise specified with CLIP model ViT-L/14.

## A. VLM Prompts

1) Prompt Template for CLIP Adapter with Context: Our prompt template guides VLM-based emotion classification for 16-frame sequences through a structured four-component analysis: emotion identification, facial feature examination, contextual assessment, and temporal progression evaluation. Our prompt enforces deterministic output by prohibiting uncertain language and requiring decisive emotion classification within a 100-150 word limit. We prompt the VLM with the input

Identify only one dominant emotion in this 16-frame sequence and provide concise evidence across multiple sentences. Start with a clear statement of the dominant emotion. Then describe the facial expression changes (eyes, mouth, eyebrows) that support this emotion. Next, explain how the contextual background reinforces this emotional state. Finally, detail the emotional progression across the frame sequence. Limit response to 100-150 words for clarity and focus. Do not list multiple emotions, do not use phrases like 'could be' or 'possibly', and avoid uncertain language. Be decisive.

Fig. 6. Qwen-3b-instruct result on sample 00001 for context information


**Image Summary:**
The figure appears to be a visual representation of a video or image sequence, showcasing a woman's face with varying expressions or in different states. 
* **Main observation**: The image presents a series of identical faces with subtle changes, possibly indicating a progression or transition.
* **Key features**: 
  + A woman's face is visible in each image.
  + The faces are arranged in a diagonal sequence, with each face slightly overlapping the one below it.
  + The woman's expression or state changes subtly across the images, but the exact nature of these changes is unclear.
* **Possible interpretation**: 
  + The figure might be illustrating a video sequence, a morphing effect, or a representation of changing facial expressions.
  + The diagonal arrangement could signify a temporal or transitional relationship between the images. 
* **Innovation or design choice**: The use of a diagonal sequence and subtle variations in the woman's face may be intended to convey a sense of movement or progression.


Model Output: The dominant emotion in this sequence is sadness. The eyes are slightly downcast, conveying a sense of melancholy. The mouth is closed, with a hint of a frown, further emphasizing the somber mood. The eyebrows are drawn together, adding to the overall expression of distress. The dark background provides no additional context, focusing all attention on the emotional state of the subject. Across the frames, there is a gradual intensification of the sadness, as the eyes become more downturned and the mouth begins to show a slight downturn, indicating a progression from mild sadness to deeper emotional turmoil.

## B. LLM Prompts

We prompt a large language model such as Gemma-3 [22] to automatically generate descriptions based on contextual information. We prompt the language model with the input:

- Q: Create a Python dictionary for a function get\_emotion\_descriptions that provides five distinct descriptions for each of the seven emotions: Happy, Sad, Neutral, Angry, Surprise, Disgust, and Fear. Each description should:
- 1) Be formatted as a string starting with 'A (video of/ a photo of) a person... ' or 'A (video/ photo) showing a person... ' to indicate a video-based context, suitable for the (DFEW/Rafdb) dataset.
- 2) Focus on specific facial action units (e.g., raised cheeks, furrowed brows, squinted eyes) and emotional cues.
- 3) Capture varied expressions of the same emotion (e.g., different intensities, contexts, or subtle variations in facial movements) while remaining consistent with the emotion's core characteristics.
- 4) Maintain a formal yet descriptive tone, with a length and detail level comparable to the examples provided.
- 5) Be suitable for classification with CLIP , emphasizing clear, vivid descriptions of facial expressions in (videos/images).

Fig. 7. a sample of static image happy from RafDB


**Image Summary:**
The figure appears to be an image of a person's face, specifically a close-up of their smiling face. The image is blurry, but it shows the person's eyes, eyebrows, nose, and mouth. The person has dark eyebrows and is smiling, showing their teeth. The background of the image is not clearly visible, but it appears to be an orange-colored shirt or sweater.

* The image is a portrait of a person.
* The person's face is the main focus of the image.
* The image is likely used to illustrate a point or provide context, but the specific purpose is unclear without further information. 
* There are no obvious charts, plots, or model architectures in the figure. 
* The image seems to be a simple portrait, possibly used as an example or for illustrative purposes.


A: Some useful visual features for facial expressions of Happy include: A (video/photo) of a person expressing happiness, with cheeks lifted high forming crow's feet around the eyes, a wide, toothy smile with upturned lips, eyes sparkling with a slight squint, and a relaxed, glowing face radiating joy.

TABLE III FACIAL EXPRESSIONS AND THEIR DESCRIPTORS

| Expression   | Descriptor                                                                              |
|--------------|-----------------------------------------------------------------------------------------|
| Happiness    | A smiling mouth, raised cheeks, wrinkled eyes, and arched eyebrows.                     |
| Sadness      | Tears, a downward-turned mouth, drooping upper eyelids, and a wrinkled forehead.        |
| Neutral      | Relaxed facial muscles, a straight mouth, a smooth forehead, and unremarkable eyebrows. |
| Anger        | Furrowed eyebrows, narrowed eyes, tightened lips, and flared nostrils.                  |
| Surprise     | Widened eyes, an open mouth, raised eyebrows, and a frozen expression.                  |
| Disgust      | A wrinkled nose, lowered eyebrows, a tightened mouth, and narrowed eyes.                |
| Fear         | Raised eyebrows, parted lips, a furrowed brow, and a retracted chin.                    |
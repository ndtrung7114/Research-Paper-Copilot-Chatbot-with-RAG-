## PE-CLIP: A Parameter-Efficient Fine-Tuning of Vision Language Models for Dynamic Facial Expression Recognition

IBTISSAM SAADI ∗ , Faculty of Graphical Systems, Univ. BTU Cottbus-Senftenberg, Germany ABDENOUR HADID, Sorbonne Center for Artificial Intelligence, Sorbonne University Abu Dhabi, UAE DOUGLAS W. CUNNINGHAM, Faculty of Graphical Systems, Univ. BTU Cottbus-Senftenberg, Germany ABDELMALIK TALEB-AHMED and YASSIN EL HILLALI, Laboratory of IEMN, CNRS, Centrale Lille, UMR

8520, Univ. Polytechnique Hauts-de-France, F-59313, France

The emergence of Vision-Language Models (VLMs) like CLIP (Contrastive Language-Image Pretraining) provides appealing solutions to various vision problems including Dynamic Facial Expression Recognition (DFER). However, most of the proposed approaches face major challenges, particularly related to inefficient full fine-tuning of the encoders and the complexity of the models. Moreover, some of the proposed methods seem to struggle with suboptimal performance due to (i) poor alignment between textual and visual representations, and (ii) ineffective temporal modeling. To address these challenges, we propose PE-CLIP, a parameter-efficient finetuning (PEFT) framework that elegantly adapts CLIP for dynamic facial expression recognition, requiring significantly reduced number of trainable parameters while maintaining high accuracy. At its core, to enhance efficiency and performance, PE-CLIP introduces two specialized adapters namely a Temporal Dynamic Adapter (TDA) and a Shared Adapter (ShA). The temporal dynamic adapter is a GRUbased module with a dynamic scaling mechanism, capturing sequential dependencies while adaptively modulating the contribution of each temporal feature to emphasize the most informative ones while mitigating irrelevant variations. The shared adapter is a lightweight adapter refine representations within both textual and visual encoders, ensuring consistent feature processing while maintaining parameter efficiency. Additionally, we leverage Multi-modal Prompt Learning (MaPLe), which introduces learnable prompts to both visual and action unit-based textual description inputs, further improving the semantic alignment between modalities and enabling the efficient adaptation of CLIP for dynamic tasks. We evaluate our proposed PE-CLIP on two benchmark datasets, namely DFEW and FERV39K, achieving competitive performance compared to state-of-the-art methods while requiring fewer trainable parameters. By striking an optimal balance between parameter efficiency and performance, PE-CLIP sets a new benchmark in resource-efficient DFER. The source code of the proposed PE-CLIP will be publicly available at https://github.com/Ibtissam-SAADI/PE-CLIP.

CCS Concepts: · Computing methodologies → Computer Vision ; Activity recognition and understanding .

Additional Key Words and Phrases: Dynamic Facial Expression Recognition, Facial Emotion Recognition, vision-language models, Parameter-Efficient fine-tuning.

Authors' Contact Information: Ibtissam Saadi, ibtissam.ssadi@b-tu.de, Faculty of Graphical Systems, Univ. BTU Cottbus-Senftenberg, Cottbus, Germany; Abdenour Hadid, Sorbonne Center for Artificial Intelligence, Sorbonne University Abu Dhabi, Abu Dhabi, UAE, abdenour.hadid@ieee.org; Douglas W. Cunningham, Faculty of Graphical Systems, Univ. BTU Cottbus-Senftenberg, Cottbus, Germany, douglas.cunningham@b-tu.de; Abdelmalik Taleb-Ahmed, abdelmalik.taleb-ahmed@uphf.fr; Yassin El Hillali, yassin.elHillali@uphf.fr, Laboratory of IEMN, CNRS, Centrale Lille, UMR 8520, Univ. Polytechnique Hauts-de-France, F-59313, Valenciennes, France.

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org. © 2025 Copyright held by the owner/author(s). Publication rights licensed to ACM. Manuscript submitted to ACM

## ACMReference Format:

Ibtissam Saadi, Abdenour Hadid, Douglas W. Cunningham, Abdelmalik Taleb-Ahmed, and Yassin El Hillali. 2025. PE-CLIP: A ParameterEfficient Fine-Tuning of Vision Language Models for Dynamic Facial Expression Recognition. 1, 1 (March 2025), 23 pages. https: //doi.org/10.1145/nnnnnnn.nnnnnnn

## 1 Introduction

Early research on Facial Expression Recognition (FER) mainly focused on static FER (SFER), which analyzes individual images to identify facial expressions [4, 44]. Fundamentally, static images may fail capturing the temporal dynamics of facial movements - an essential factor in understanding human emotions. Dynamic FER (DFER), on the other hand, utilizes video sequences to analyze temporal changes in facial expressions, capturing the progression of facial dynamics over time. This enables a more nuanced understanding of emotional states, making DFER better suited for real-world applications. In particular, the availability of in-the-wild DFER datasets, such as DFEW [24], FERV39k [54], and MAFW [35], which closely reflect real-world conditions, has advanced the field but also presents inherent challenges. These include occlusions, motion blur, non-frontal faces, and low-resolution images, all of which hinder the accurate analysis of dynamic facial features. Researchers have explored various approaches to address these challenges. Early methods used Convolutional Neural Networks (CNNs) for spatial feature extraction, combined with Recurrent Neural Networks (RNNs) for temporal modeling (CNN-RNN) [29, 48]. Other approaches leveraged 3D Convolutional Neural Networks (3D CNNs) [13, 26, 52] to jointly model spatial and temporal information, providing a unified representation of facial dynamics. Transformer-based architectures [30, 56, 66] have also been proposed to leverage global attention and long-range dependency modeling to improve spatio-temporal feature learning. Despite of the notable advances in the proposed works, some challenges still remain. The primary issue lies in the effective modeling of the complex temporal correlations within facial expression sequences, especially in the presence of subtle and hidden expressions. Furthermore, the scarcity of the training data in existing DFER datasets limits the development of deep models. To tackle these challenges, recent works like MAE-DFER [47] and MARLIN [3] have utilized large-scale self-supervised pretraining on unlabeled facial videos to enhance learning from limited data and improve temporal modeling through techniques such as mask modeling. However, despite achieving promising results, such methods usually involve high computational costs due to the heavy pretraining and inadequate representation of subtle temporal variations in facial expressions.

More recently, researchers have begun exploring vision-language models due to their exceptional generalization capabilities across various downstream tasks. These models, such as Contrastive Language-Image Pretraining (CLIP) [42], represent a significant shift from vision-only approaches by integrating textual and visual modalities. By leveraging the alignment between visual and textual input, vision-language models have shown great promise in enhancing the understanding of facial expressions. Recent works like CLIPER [31] and DFER-CLIP [67] have adapted CLIP for DFER, introducing textual prompts that provide additional semantic information to visual features and achieving notable improvements in performance. However, while these CLIP-based methods have made significant progress, they also face new challenges. Many of the approaches require full fine-tuning of the image encoder, leading to high computational costs and resource-intensive training. This limits their practicality, especially in resource-constrained scenarios. Furthermore, temporal modeling in these methods often relies on temporal average pooling or singlelayer Transformers, which struggle to capture complex short- and long-term dependencies crucial for dynamic facial expression analysis. Additionally, while textual prompts provide valuable semantic context, existing methods often fail to fully exploit enriched and task-specific textual descriptions tailored to dynamic facial sequences. This limitation Manuscript submitted to ACM

reduces the alignment between visual and textual modalities, leading to suboptimal performance in capturing dynamic facial expressions. To mitigate the high computational cost associated with fine-tuning large pre-trained models, recent efforts have explored parameter-efficient fine-tuning (PEFT) strategies [6, 22]. However, these approaches primarily focus on single-modality adaptation and employ simplistic temporal modeling techniques. They lack dedicated temporal adapters specifically designed for CLIP in DFER.

From the observations above, we believe that there is a need for methods that leverage advancements in PEFT while incorporating specialized temporal modeling mechanisms. Based on this motivation, we propose PE-CLIP, a novel parameter-efficient adaptation framework designed to adapt CLIP for DFER. PE-CLIP introduces specialized components to efficiently model temporal dynamics, improve alignment between the two modalities' representations, and achieve competitive performance with reduced computational cost. Unlike prior works that rely on computationally expensive architectures or inadequate temporal modeling, PE-CLIP integrates adapters and prompt learning to provide a more efficient and robust solution.

Our proposed framework comprises two adapter modules, namely the Temporal Dynamic Adapter (TDA) and a Shared Adapter (ShA). The temporal dynamic adapter utilizes a GRU-based architecture with a dynamic scaling mechanism to capture both short- and long-term temporal dependencies while adaptively emphasizing the most informative temporal features in video sequences. The shared adapter is a lightweight vanilla adapter that efficiently refines features across both textual and visual modalities. Additionally, PE-CLIP leverages Multi-modal Prompt Learning (MaPLe) [12] to adapt both textual and visual inputs by introducing a learnable prompt to both inputs. The textual

Fig. 1. Performance comparison of dynamic facial expression recognition on the DFEW dataset. This chart highlights the trade-off between the number of tunable parameters (in millions) and model accuracy (measured as weighted average recall, WAR). The bubble size represents the model size, indicating the total number of trainable parameters. Our proposed framework, PE-CLIP (highlighted in red), achieves superior performance with significantly fewer tunable parameters ( &lt; 6% of the whole model's parameters) compared to state-of-the-art methods. Models included in the comparison are IAL [28], CEFLNet [36] , EC-STFL [24], Former-DFER [66], EST [37], DFER-CLIP [67], and CLIPER [31].


**Image Summary:**
The figure presents an accuracy comparison across tunable parameters for various models, showcasing their performance on the DFW dataset. The plot illustrates the trade-off between model accuracy and the number of tunable parameters.

* **Main purpose**: The figure compares the accuracy of different models against the number of tunable parameters, highlighting their efficiency and effectiveness.
* **Key components and data points**:
	+ **Models**: The figure includes several models, such as FE-CLIP, IKL, Former-DFER, CEFLNet, EST, DFER-CLIP, CLIP-ER, and EC-SETTL, each represented by a distinct colored bubble.
	+ **Accuracy and tunable parameters**: The y-axis represents the accuracy on DFW (%), ranging from 50 to 80, while the x-axis represents the number of tunable parameters in millions (M), ranging from 0 to 100.
	+ **Model sizes**: A gray bubble plot in the bottom-left corner illustrates the model sizes in terms of parameters (1M, 10M, 100M, and 1000M).
* **Interactions and trends**:
	+ The plot shows that FE-CLIP (red) achieves the highest accuracy with a relatively small number of tunable parameters.
	+ Other models, such as IKL and EST, have lower accuracy but also fewer tunable parameters.
	+ EC-SETTL has a large number of tunable parameters but lower accuracy.
* **Special insights**:
	+ The figure highlights the efficiency of FE-CLIP, which outperforms other models with fewer tunable parameters.
	+ The plot provides a visual comparison of the models' performance, allowing for the identification of trends and trade-offs between accuracy and model complexity.


Manuscript submitted to ACM

supervision is enriched using facial action units (AUs) [12] descriptions, which provide semantically meaningful and expression-specific representations that enhance alignment with dynamic visual features. PE-CLIP effectively balances computational efficiency and model performance, as illustrated in Figure 1. PE-CLIP indeed achieves superior accuracy while reducing tunable parameters, requiring less than 6% of the total model parameters. Comprehensive evaluation on benchmark datasets, including DFEW and FERV39K, validates the robustness and effectiveness of PE-CLIP for dynamic facial expression recognition.

The main contributions of this work can be summarized as follows:

- We propose PE-CLIP, a new parameter-efficient framework designed for dynamic facial expression recognition. By leveraging lightweight adapter modules and multi-modal prompt learning. PE-CLIP enhances visual-textual alignment in CLIP while maintaining computational efficiency.
- We introduce a Temporal Dynamic Adapter (TDA) which is a GRU-based module with a dynamic scaling mechanism, enabling adaptive emphasis on significant temporal variations.
- We introduce a Shared Adapter (ShA) which is a vanilla adapter applied across both the textual and visual modalities to improve representations, providing consistent feature refinement while maintaining parameter efficiency within frozen CLIP encoders.
- We leverage Multi-modal prompt Learning (MaPLe) to adapt both textual and visual inputs. For textual input, we enrich prompts with Action Unit (AU) descriptions, providing semantically rich and contextually relevant prompts for expressions. This enhancement strengthens semantic alignment between textual and visual representations, ensuring more expressive feature adaptation for DFER.
- We conduct extensive experiments and comparison with state-of-the-art on benchmark datasets, validating the effectiveness of our proposed framework.

The rest of this article is structured as follows: Section 2 provides an overview of related works, highlighting advancements in DFER, discussing CLIP model applications, and parameter-efficient transfer learning techniques. Section 3 introduces the proposed PE-CLIP framework, detailing its architecture and core components. Section 4 presents the extensive experimental analysis, including the experimental data, the implementation details, the obtained results, the comparison against state-of-the-art and a thorough ablation study to gain insight into the contribution of each part of the proposed framework. Finally, Section 5 draws conclusions and highlights potential future research directions.

## 2 Related Work

Dynamic facial expression recognition aims to understand and classify facial expressions in videos by capturing both spatial and temporal dynamics. Early approaches primarily relied on handcrafted features, such as Local Binary Patterns (LBP) [1], evaluated on lab-controlled datasets [65], [38]. While these methods were effective in controlled settings, their limited ability to generalize to real-world scenarios restricted their applicability. With the advent of deep learning and the availability of large-scale in-the-wild datasets [35], [24], [54], data-driven techniques have become the foundation for advancing DFER research. Recent deep learning-based DFER methods can be broadly categorized into three main categories. The first category is CNN-RNN-based methods which typically utilizes CNNs to extract spatial facial features from each frame, followed by RNNs to model temporal dependencies across sequences. Commonly used CNN backbones include VGG [46] and ResNet [20], while LSTM [21] and GRU [9] were widely used for the temporal modeling. For instance, the authors in [48] enhanced the LSTM's ability for long-term contextual modeling by augmenting it with a Manuscript submitted to ACM

self-attention mechanism. The work in [29] introduced a multi-modal recurrent attention network designed to capture temporal features by integrating multi-dimensional information. More recently, a hybrid CNN-RNN architecture using time distributed layers for sequential video processing was proposed [41], demonstrating improved efficiency. The second category of methods, 3D CNN-based methods, involves leveraging 3D CNNs to jointly capture spatial and temporal information [50]. Early works in this category such as [13] employed 3D-CNNs to model video appearances and motions. Similarly, the Multi-3D Dynamic Facial Expression Learning (M3DFEL) model introduced in [52] generated 3D instances to model short-term temporal relationships and utilized 3D-CNNs for feature extraction. In another work [26], the authors utilized two 3D-CNN architectures: a 3D ResNet model to extract feature vectors from video sequences and a 3D DenseNet model for emotion classification. The third and emerging category of methods are based on transformers. These methods have gained attention due to the great success of transformer models [10]. Transformers have been utilized as spatial, temporal, or spatiotemporal feature extractors for DFER. For example, the work in [66] introduced Former-DFER, which combined convolutional spatial transformers with temporal transformers to extract robust spatial and temporal facial features. In another work [64], a multimodal framework based on Transformers was proposed, integrating audio, video, and text modalities for more comprehensive emotional feature extraction. In [30], the authors developed a global convolution-attention block that rescaled feature map channels and used temporal transformers to capture temporal relationships. More recently, Jin et al. proposed a transformer-embedded spectral-based graph convolution network that interacts with complex relationships among facial regions of interest (ROIs) for FER [25].

Despite the notable progress, most of the methods reported above face some limitations. For instance, CNN-RNNbased approaches seem to struggle with effectively capturing the temporal correlations, particularly when dealing with subtle or long-term dependencies in dynamic facial expressions. While 3D CNNs jointly model spatial and temporal information, they suffer from the high computational costs and the scalability issues when applied to deeper architectures. Transformer-based methods, though effective in leveraging global attention, are computationally intensive and requiring large training datasets. To cope with some of these challenges, researchers started looking at vision-language models, particularly CLIP [42], due to their adaptability across a range of tasks [15, 34, 45, 61]. CLIP offers the unique capability to integrate visual and textual modalities, which has been applied to DFER with promising results. Several recent studies have proposed adaptations of CLIP for DFER. For instance, the authors in [67] introduced DFER-CLIP, and extended CLIP by incorporating a transformer-based temporal module, which improved the temporal modeling capabilities but required full fine-tuning of both the CLIP image encoder and the additional module, leading to inefficiencies in training and computational cost. similarly, CLIPER [31] was introduced as a two-stage training paradigm to adapt CLIP for DFER but relied heavily on temporal average pooling to aggregate video features, limiting its ability to capture nuanced temporal dynamics. Recently, the authors in [63] proposed a novel visual language model that captures and aggregates dynamic features of expressions in semantic supervision via Inter-Frame Interaction Transformer (Inter-FIT) and Multi-Scale Temporal Aggregation (MSTA). While these methods demonstrate the potential of CLIP's pre-trained capabilities, they remain computationally demanding and often lack effective temporal modeling and robust semantic alignment.

As the scale of pre-trained models continues to grow, the computational demands for fully fine-tuning these models have become increasingly prohibitive. To mitigate this issue, Parameter-Efficient Transfer Learning (PETL) techniques [22] have been developed, initially for natural language processing (NLP) tasks, and later adapted for computer vision. PETL methods aim to significantly reduce the number of trainable parameters, thereby lowering computational costs while maintaining or enhancing model performance. These techniques are broadly classified into two categories: adapter learning, which involves inserting lightweight modules into model layers for incremental

fine-tuning [6, 57, 59], and prompt learning [23, 58, 60], which incorporates learnable tokens to adapt the input for specific tasks. In the context of DFER, few studies have explored PETL techniques, particularly for adapting static facial expression models to dynamic video-based recognition. For instance, FE-Adapter [16] introduced a single adapter leveraging dynamic dilated convolutions to improve video emotion recognition. Similarly, S2D [7] proposed a learnable Temporal Modeling Adapter (TMA) based on multi-head self-attention, inserted between adjacent transformer blocks within a residual structure. However, these approaches primarily focus on adapting the vision encoder rather than multi-modal alignment. In contrast, our method explores both adapters and prompt learning to enhance efficiency and performance. Specifically, we introduce the Temporal Dynamic Adapter (TDA), a GRU-based module designed for effective temporal modeling, and the Shared Adapter (ShA) to refine features while ensuring consistent processing across modalities. Additionally, we leverage MaPLe, incorporating enriched textual descriptions to further improve vision-language alignment, ultimately striking an optimal balance between parameter efficiency and recognition performance in DFER.

## 3 Proposed Framework

This section details the proposed PE-CLIP framework, which builds on the pre-trained CLIP model [42] and adapts it for DFER using parameter-efficient fine-tuning. The core components of our methodology are described in detail. Section 3.1 introduces the foundational concepts of the CLIP model and provides an overview of the PE-CLIP framework. Sec 3.2 focuses on visual feature extraction and temporal modeling. Section 3.3 explains textual prompt tuning, and Section 3.4 presents classification via cosine similarity. The complete pipeline of the framework is illustrated in Figure 2.

## 3.1 Overview of PE-CLIP

CLIP [42] is a vision-language model designed to learn a shared embedding space for images and text. It comprises two separate encoders: an image encoder and a text encoder, independently extracting high-dimensional embeddings from visual and textual inputs. During training, CLIP optimizes a contrastive loss function to align image and text embeddings by maximizing the similarity of matching pairs while minimizing that of mismatched pairs. For classification tasks, CLIP projects visual features 𝑣 and textual features 𝑡 𝑘 (representing class labels 𝑘 ) into a shared embedding space. The prediction of an image's class using the pre-trained CLIP model can be formulated as:

$$P ( k | v ) = \frac { \exp ( \cos ( v , t _ { k } ) / \tau ) } { \sum _ { j = 1 } ^ { C } \exp ( \cos ( v , t _ { j } ) / \tau } ,$$

where cos ( 𝑣, 𝑡 𝑘 ) denotes the cosine similarity between the visual and textual embeddings, 𝐶 is the total number of classes, and 𝜏 is a learnable temperature parameter. This shared embedding space allows CLIP to perform zero-shot classification by matching image embeddings to textual embeddings derived from class names or prompts. In this work, we effectively and efficiently adapt CLIP for DFER using adapters and prompt tuning. As illustrated in Figure 1, the proposed PE-CLIP framework comprises three main components: visual feature extraction and temporal modeling, textual feature extraction, and classification. For the visual feature extraction part, a facial expression video sequence consisting of 𝑇 frames is processed using the frozen CLIP visual encoder (ViT-B/16). The visual embeddings for each frame are refined by lightweight adapters, specifically the Shared Adapter (ShA), applied after the Multi-Head SelfAttention (MHSA) layers to efficiently refine the extracted features, and the Temporal Dynamic Adapter (TDA), applied after the Multi-Layer Perceptron (MLP) layers to model temporal dependencies across frames. In the textual feature extraction part, fine-grained prompts derived from facial action units (AUs) based on the Facial Action Coding System Manuscript submitted to ACM

(FACS) [12] are used to replace class names, providing richer semantic information as established in prior work [43]. These prompts are further refined by introducing learnable tokens via the Multi-modal Prompt Learning (MaPLe) [27] method, enabling the model to better capture nuanced relationships between textual descriptions and dynamic facial expressions. The textual embeddings are then processed using the ShA adapter to refine extracted features consistently and the Textual Adapter (TA) to enhance the representation quality before alignment with the visual features. Finally, in the classification part, the refined visual and textual embeddings are projected into the shared embedding space, where cosine similarity determines the class label. Further details on these components are provided in the subsequent sections.

## 3.2 Visual Feature Extraction and Temporal Modeling

A key challenge in adapting the pre-trained CLIP model for DFER is achieving effective temporal modeling across video frames while ensuring parameter efficiency. Unlike static image recognition tasks or general video recognition, DFER requires modeling subtle short- and long-term dependencies in facial expressions. Although CLIP's pre-trained Vision Transformer (ViT) encoder [2] excels in extracting spatial representations, it lacks mechanisms to directly model the

Fig. 2. Overall architecture of the proposed PE-CLIP model. The model takes tokenized AU-based textual descriptions C 𝑡 and embedded image sequences X 𝑡 , enriched with MaPLe learnable tokens as inputs. These representations are processed through CLIP encoders, where the Shared Adapter (ShA) improves the representation learning across textual-visual modalities. Additionally, the Temporal Dynamic Adapter (TDA) with dynamic scaling, captures the key temporal dependencies in the vision branch, while the Textual Adapter (TA) enhances the textual representations. The resulting visual ( f 𝑣 ) and textual ( f 𝑡 ) embeddings are mapped into CLIP's shared space, where classification is performed via cosine similarity to associate expressions with their corresponding labels.


**Image Summary:**
The figure illustrates the architecture of a multimodal fusion model, specifically designed for audiovisual classification tasks. **Main Purpose**: The model addresses the challenge of integrating textual, visual, and temporal features to improve classification performance.

**Overall Structure**: The architecture consists of several key components:
* **Textual Feature Extraction**: A frozen textual encoder, which extracts features from input text data.
* **Audio/Visual Feature Extraction and Temporal Modeling**: A stack of audio and video adapters, which process input audio and video data, respectively.

**Key Components**:
* **Adapters**: The model employs several types of adapters, including:
	+ **Textual Adapter (TA)**: A frozen textual adapter that extracts textual features.
	+ **Back Adapters**: Two adapters (blue and yellow) that process audio and video features, respectively.
	+ **TDA Adapter**: A temporal dynamic adapter that integrates audio and video features.
	+ **Temporal Dynamic Adapters (TDAs)**: Two TDAs (purple and green) that model temporal relationships in audio and video data.
* **Classification**: A classification module that takes the output of the adapters and generates a classification label.

**Interactions and Data Flow**:
* The textual features are extracted and fed into the classification module.
* The audio and video features are processed through the back adapters and TDA adapters, respectively.
* The outputs of the TDA adapters are fed into the classification module.
* The model uses dynamic routing, skip connections, and residual connections to facilitate information flow between components.

**Special Innovations and Unique Design Choices**:
* The use of adapters allows for efficient and flexible multimodal fusion.
* The incorporation of temporal dynamic adapters enables the model to capture complex temporal relationships in audio and video data.
* The model uses a combination of frozen and trainable components, allowing for efficient training and adaptation to new tasks.


temporal dynamics critical for DFER. To address this limitation, we extend the frozen CLIP visual encoder with lightweight, parameter-efficient adapters specifically designed to refine spatial features and capture temporal dependencies. The process begins with frame-level feature extraction from a facial expression video sequence X ∈ R 𝑇 × 𝐻 × 𝑊 × 3 , where 𝑇 is the temporal length, and 𝐻 × 𝑊 denotes the spatial resolution of each frame. Each frame X 𝑡 ∈ R 𝐻 × 𝑊 × 3 is divided into non-overlapping patches of size 𝑃 × 𝑃 , resulting in 𝑀 = ( 𝐻 · 𝑊 )/ 𝑃 2 patches per frame. These patches are flattened and projected into a 𝑑 -dimensional latent space via a patch embedding layer, producing patch embeddings X 𝑣, 𝑖 𝑀 𝑖 = 1 ∈ R 𝑑 . The learnable prompts P 𝑣 are prepended to these patch embeddings and then are processed within the frozen CLIP visual encoder through a series of transformer layers comprising the MHSA layer and MLPs. After processing, the class token is used to derive a frame-level feature embedding v 𝑡 ∈ R 𝑑 . Consequently, a sequence of frame-level embeddings V = v 1 , v 2 , . . . , v 𝑇 is obtained, where each v 𝑡 captures the spatial characteristics of the corresponding frame. These embeddings are then passed into lightweight adapters for further refinement, as described below:

Spatial Refinement with Shared Adapter (ShA): To adapt frame-level features for DFER, we introduce the Shared Adapter (ShA), a lightweight bottleneck module applied after the MHSA layers of the CLIP visual encoder. The ShA refines spatial feature representations while maintaining computational efficiency through a reduction-expansion mechanism. Following the MHSA operation and layer normalization (LN), the ShA operates as follows:

$$H _ { M H S A } = M H S A ( L N ( H _ { i n p u t } ) ) .$$

The input feature H MHSA is reduced using a down-projection matrix W 𝑑 ∈ R 𝑑 / 𝑟 × 𝑑 , where 𝑟 is the reduction factor:

$$H _ { d o w n } = H _ { M H S A } \cdot W _ { d } ^ { \top } .$$

The reduced feature is passed through a GELU activation function to introduce non-linearity:

$$H _ { a c t } = G E L J ( H _ { d o w n } ) .$$

The original dimensionality is restored using an up-projection matrix W 𝑢 ∈ R 𝑑 × 𝑑 / 𝑟 :

$$H _ { u p } = H _ { a c t } \cdot w _ { u } ^ { \top } .$$

Finally, the adapter integrates a residual connection by adding its output back to the original input to the MHSA layer:

$$H _ { a d a p t } = H _ { i p u t } + H _ { u p } .$$

By refining spatial features through this adapter after the MHSA layers, the ShA enables task-specific adaptation without introducing significant computational overhead.

Temporal Modeling with Temporal Dynamic Adapter: Dynamic facial expressions evolve over time, necessitating robust modeling of temporal dependencies. Existing methods, specifically based on the CLIP model, frequently rely on transformer-based temporal models or simple average pooling layers. However, transformer-based approaches, though powerful, are computationally expensive, and average pooling layers often fail to capture subtle temporal dynamics, particularly in short sequences typical of DFER. To address these challenges, we propose the Temporal Dynamic Adapter (TDA), which combines a recurrent neural network, specifically, Gated Recurrent Unit (GRU) [8] for temporal modeling with a learnable dynamic scaling mechanism that adaptively refines temporal feature representations based on their Manuscript submitted to ACM

relevance. The TDA operates after the MLP layers of the visual encoder, at its core, the TDA employs a GRU due to its efficiency in modeling sequential dependencies while requiring fewer computational resources compared to transformer-based temporal models. This makes GRU particularly suitable for DFER, where video sequences often comprise 16 frames. The GRU processes a sequence of input features H adapt ∈ R 𝑇 × 𝑑 , where 𝑇 is the number of frames and 𝑑 is the feature dimension. To further optimize computational efficiency, the input features are first projected into a lower-dimensional space using a down-projection matrix W 𝑑 ∈ R 𝑑 / 𝑟 × 𝑑 , where 𝑟 is the reduction factor:

$$H _ { d o w n } = H _ { M L P } \cdot W _ { d } ^ { \top } .$$

The GRU processes the reduced features H down ∈ R 𝑇 × 𝑑 / 𝑟 and computes hidden states for each time step, enabling the model to capture temporal correlations across frames:

$$h _ { t } = \text {GR} ( \mathbf H _ { t , d o w n } , \mathbf h _ { t - 1 } ) ,$$

where h 𝑡 -1 is the hidden state from the previous frame. This recurrent mechanism effectively models the subtle dynamics of facial expressions over time, leveraging sequential dependencies in video sequences.

To introduce non-linearity and enhance representational capacity, the GRU output h 𝑡 ∈ R 𝑑 / 𝑟 is passed through a GELU activation function:

$$h _ { t } = G E L U ( \mathbf h _ { t } ) .$$

Following this, the activated features are restored to their original dimensionality using an up-projection matrix W 𝑢 ∈ R 𝑑 × 𝑑 / 𝑟 :

$$H _ { t , u p } = h _ { t } \cdot W _ { u } ^ { \top } .$$

By integrating this lightweight yet effective temporal adapter, the TDA strikes a balance between parameter efficiency and the ability to capture temporal dynamics.

Adaptive Emphasis with Dynamic Scaling: In adapter tuning for NLP and 2D vision tasks [6, 19], the scaling factor plays a pivotal role in determining the importance of features during adaptation. Traditionally, this factor is manually defined, which works well for static tasks but becomes less adequate in dynamic settings like DFER. Video sequences in DFER exhibit varying levels of frame importance; some frames capture critical expression transitions, while others contain less relevant information. A fixed scaling mechanism fails to account for this variability, leading to suboptimal feature adaptation. To address this challenge, we propose a dynamic scaling mechanism inspired by [71], which enables adaptive weighting of frame's feature representation based on their contribution to temporal modeling. Instead of assigning uniform importance to all frames, this mechanism learns per-frame scaling factors through a learnable linear transformation, dynamically adjusting the contribution of each frame's feature representation. This ensures that informative temporal features are emphasized, while noisy or redundant ones are down-weighted, enhancing robustness and efficiency in temporal feature extraction.

The dynamic scaling factor is computed from MLP-transformed features before being applied after GRU processing,

providing a frame-specific weighting mechanism. Specifically, a learnable linear layer generates scaling factors for each frame's feature representation:

$$W _ { s c a l e } = R e U ( l i n e a r ( H _ { M L P } ) )$$

where H 𝑡, MLP ∈ R 𝑑 represents the MLP-processed feature representation for frame 𝑡 , and ReLU ensures non-negative scaling factors. These scaling factors are then applied post-GRU to adaptively focus on the most informative temporal variations as follows:

$$H _ { t , s c a l e d } = H _ { t , u p } \cdot W _ { s c a l e } .$$

## 3.3 Textual Feature Extraction and Alignment

Adapting pre-trained vision-language models such as CLIP for DFER requires constructing semantically rich textual prompts that effectively align with the fine-grained facial expressions, as demonstrated in [67], [31]. Existing methods often rely on simple class names or manually crafted prompts (e.g., 'A photo of a {class}'), which lack the necessary granularity to distinguish subtle expression variations. While advanced prompt learning approaches like CoOp [70], CoCoOp [69] introduce learnable tokens to optimize textual prompts, they primarily refine text representations while keeping the visual input unoptimized. This imbalance in adaptation limits their effectiveness for DFER, where subtle temporal and spatial cues contribute to emotion recognition. To address these challenges, we explore AU descriptions as textual prompts, enriching semantic representations with detailed facial muscle movements. Following a similar approach to visual inputs, we incorporate MaPle\_based textual prompts P 𝑡 into enriched textual embeddings. These are then processed through the frozen text encoder, where the ShA adapter refines feature representations, while the TA adapter further enhances the extracted features, ensuring robust and expressive text embeddings for DFER.

Table 1. Facial Expressions and Their Associated Action Units (AUs) Descriptions for FER [43].

| Facial Basic Expressions   | AU-Based Descriptions                                                                                        |
|----------------------------|--------------------------------------------------------------------------------------------------------------|
| Happiness                  | Cheek Raiser, Lip Corner Puller.                                                                             |
| Sadness                    | Inner Brow Raiser, Brow Lowerer, Lip Corner Depressor                                                        |
| Neutral                    | Relaxed Muscles, Even Eyebrows, Closed Lips, Calm Eyes, Smooth Forehead                                      |
| Anger                      | Brow Lowerer, Upper Lid Raiser, Lid Tightener, Lip Tightener                                                 |
| Surprise                   | Inner Brow Raiser, Outer Brow Raiser, Upper Lid Raiser, Jaw Drop                                             |
| Disgust                    | Nose Wrinkler, Lip Corner Depressor, Lower Lip Depressor                                                     |
| Fear                       | Inner Brow Raiser, Outer Brow Raiser, Brow Lowerer, Upper Lid Raiser, Lid Tightener, Lip Stretcher, Jaw Drop |

Leveraging Action Units for Enriched Textual Prompts: Traditional textual prompts in DFER often lack semantic specificity, as they rely on abstract class names such as "Surprise" or "Fear." These simplistic prompts fail to capture detailed contextual information about the facial features and muscle movements that define each expression, thereby limiting their effectiveness in aligning with visual features. Inspired by works such as [11, 43], which emphasize the relationship between facial expressions and AUs defined in the facial action coding system, we incorporate AU-based descriptions into textual prompts to enrich their semantic content. AUs describe specific facial muscle movements, providing a granular breakdown of facial dynamics. For example, as shown in Table 1, the expression "Surprise" is associated with features such as Inner Brow Raiser (AU1), Outer Brow Raiser (AU2), and Jaw Drop (AU26). By leveraging these AU-based descriptions, we provide semantically rich prompts that better capture the nuances of facial expressions, Manuscript submitted to ACM

allowing for stronger alignment with expression-relevant visual features. Formally, for a given expression class 𝑐 𝑘 , the textual prompt 𝑇 𝑘 is directly constructed using the fine-grained AUs descriptions associated with the class and represented as:

$$T _ { k } = \{ A U _ { 1 } , A U _ { 2 } , \dots , A U _ { n } \} ,$$

where AU 𝑖 denotes the textual description of the 𝑖 -th Action Unit corresponding to the expression. These fine-grained prompts replace the abstract class names with semantically rich descriptions of facial muscle movements, enabling the model to better align visual features with textual information.

Enhancing Alignment with Multi-modal Prompt Learning (MaPLe): To improve the alignment between visual and textual modalities, we integrate Multi-modal Prompt Learning, a framework designed to jointly adapt both image and text encoders in vision-language models [27]. Unlike single-modality prompt learning approaches, MaPLe introduces learnable tokens into both the textual and visual inputs, improving alignment. In MaPLe, the textual encoder processes AU-enriched textual prompts T 𝑘 (as detailed earlier) along with learnable tokens P 𝑡 ∈ R 𝑁 𝑡 × 𝑑 , where 𝑁 𝑡 is the number of learnable tokens, and 𝑑 is the embedding dimension. These learnable tokens, incorporated with the AU-Tokenized text to form C 𝑡 , which are then passed to the textual encoder to produce the refined textual representation:

$$f _ { t } = \text {TextEncoder} ( C _ { t } ) ,$$

where C 𝑡 are textual embeddings. Similarly, MaPLe adapts the visual encoder by introducing learnable tokens P 𝑣 ∈ R 𝑁 𝑣 × 𝑑 , where 𝑁 𝑣 is the number of visual learnable tokens. These tokens are prepended to the visual embedding to form X 𝑣 , allowing the vision encoder to refine its representations and better align with the textual embeddings. The refined visual representation f 𝑣 is computed as:

$$f _ { v } = \text {ImageEncoder} ( X _ { v } ) ,$$

To further enhance this alignment, MaPLe conditions the vision prompts on language prompts via a vision-language (V-L) coupling function, inducing mutual synergy between the two modalities.

## 3.4 Classification via Cosine Similarity

Leveraging the shared embedding space of CLIP, the refined visual representation f 𝑣 , which encapsulates the temporal features of the video sequence, is aligned with the refined textual embeddings f 𝑡 . The cosine similarity metric quantifies the alignment between these embeddings, ensuring effective matching of the temporal with the semantic information embedded in the textual prompts (See Equation (1)). Since the cosine similarity scores do not inherently represent probabilities, we optimize the model using a cross-entropy loss function, which internally applies a softmax operation to normalize the scores. This ensures that the model learns a probability distribution over the classes, making the classification process robust. Finally, the emotion class with the highest probability is selected as the predicted class.

## 4 Experimental Analysis

To assess the performance of PE-CLIP, we performed extensive experiments on two widely-used benchmark datasets: DFEW [24] and FERV39k [54]. A brief overview of these datasets is provided in Section 4.1. Section 4.2 outlines the implementation setup. The results and comparison against state-of-the-art methods on both datasets are presented in Section 4.3. Furthermore, Section 4.4 includes ablation studies conducted on the DFEW dataset to analyze the Manuscript submitted to ACM

contributions of each individual component of our framework. Finally, Section 4.5 presents qualitative visualizations that illustrate the model's behavior.

## 4.1 Dataset Description

DFEW [24] is a large-scale, in-the-wild benchmark dataset introduced in 2020. It is one of the most widely used benchmarks for dynamic facial expression recognition, consisting of over 16,000 video clips extracted from more than 1,500 movies worldwide. The dataset encompasses several challenging scenarios, including extreme illumination conditions, occlusions, and variations in head poses. Each video clip is labeled by professional annotators ten times and classified into one of seven basic facial expressions: happiness, sadness, neutral, anger, surprise, disgust, and fear. The dataset is divided into five equal, non-overlapping subsets, and a 5-fold cross-validation protocol is adopted to ensure consistency and fair evaluation.

FERV39K [54], released in 2022, is currently the largest publicly available in-the-wild DFER dataset. It comprises 38,935 video clips collected across four scenarios and further categorized into 22 fine-grained scenes. To ensure high-quality annotations, each clip is labeled by 30 professional annotators and classified into one of the seven basic expressions, similar to DFEW. The dataset is randomly divided into a training set (31,088 clips) and a testing set (7,847 clips), corresponding to 80% and 20% of the data, respectively. For consistency and fair comparison, we utilized the officially provided training and testing splits.

## 4.2 Implementation Setup

Data Pre-processing: For both DFEW and FERV39K datasets, the preprocessed facial regions of video frames, as provided in the datasets, are directly utilized. Each video sequence is preprocessed by resizing and cropping 16 consecutive frames to a uniform size of 224 × 224 pixels. To mitigate overfitting and enhance generalization, various data augmentation techniques are applied, including random cropping, random horizontal flipping, and color jittering, as suggested in [7, 47, 68]. Additionally, to further increase the diversity of training data, we integrate Mixup [62] and FMix [18] techniques. During training, a random probability 𝑝 determines the type of augmentation applied. If 𝑝 &lt; 0 . 4, Mixup is used, blending data and targets using a Beta distribution with a parameter 𝛼 = 0 . 4. If 𝑝 is between 0.4 and 0.7, FMix generates binary masks based on the given 𝛼 and decay power, combining the input data with shuffled samples to introduce new variations. For 𝑝 ≥ 0 . 7, no augmentation is applied. This dynamic augmentation strategy balances the original and augmented samples, enhancing the model's robustness to variations in training data and improving performance.

Training Setting: All experiments for the proposed PE-CLIP framework are conducted using the CLIP model with a ViT-B/16 backbone, implemented in PyTorch. Training is performed on two NVIDIA Quadro RTX 5000 GPUs, each with 16 GB of memory. To ensure parameter efficiency, only the adapter and prompt learner parameters, totaling 9M trainable parameters, are fine-tuned, while the visual and text encoders remain frozen. The adapters employ a reduction factor 𝑟 of 8 to achieve parameter efficiency without sacrificing performance. For the DFEW dataset, training is performed for 30 epochs in an end-to-end manner. The AdamW optimizer is used with an initial learning rate of 2 × 10 -5 , adjusted via a cosine learning rate scheduler with a warmup period of 3 epochs. Separate learning rates are set for different components: 2 × 10 -4 for the adapters and 3 × 10 -5 for the prompt tokens. The weight decay is set to 0.01, and the batch size is set to 8. For the FERV39K dataset, the model is trained for 20 epochs using the AdamW optimizer and Manuscript submitted to ACM

cosine learning rate scheduler with a warmup period of 2 epochs. The initial learning rate is 4 × 10 -5 , while the weight decay and batch size remain consistent with the DFEW settings. These configurations used in our experiments are illustrated in Table 2.

Table 2. Hyperparameter Configurations for Training PE-CLIP on DFEW and FERV39K Datasets.

| Hyperparameters          | DFEW       | FERV39K    |
|--------------------------|------------|------------|
| Batch size               | 8          | 8          |
| Learning rate (adapters) | 2 × 10 - 4 | 2 × 10 - 4 |
| Learning rate (prompts)  | 3 × 10 - 5 | 3 × 10 - 5 |
| Weight decay             | 0.01       | 0.01       |
| Optimizer                | AdamW      | AdamW      |
| Scheduler                | CosineLR   | CosineLR   |
| Warmup                   | 3          | 2          |
| Reduction factor         | 8          | 8          |
| Training epochs          | 30         | 20         |

Evaluation Metrics: We evaluate the performance of our model using two key metrics: Weighted Average Recall (WAR) and Unweighted Average Recall (UAR). WAR accounts for class distribution by weighting each class's recall according to its frequency, making it particularly relevant for imbalanced datasets. UAR, in contrast, treats all classes equally, providing a balanced evaluation of performance across categories. Consistent with prior studies, we report both metrics.

## 4.3 Experimental Results

We evaluated the effectiveness of our proposed PE-CLIP method, by comparing it against existing state-of-the-art methods on two benchmark in-the-wild datasets, DFEW and FERV39K.

Results on DFEW: Table 3 presents the average performance of PE-CLIP across 5-fold cross-validation on the DFEW dataset. Our proposed method achieves a UAR of 62.82% and a WAR of 74.04%, demonstrating its effectiveness against state-of-the-art methods. Notably, PE-CLIP outperforms vision-only approaches such as M3DFEL[53] and Dual-STI[33], and achieves an improvement of 6.16% in UAR and 4.67% in WAR over AEN [28]. This highlights its ability to extract richer, more discriminative features for dynamic facial expression modeling. When compared to CLIP-based methods, PE-CLIP consistently surpasses their performance, with improvements of 3.21% in UAR and 2.79% in WAR over DFERCLIP. Furthermore, PE-CLIP outperforms the recently proposed CLIP-Guided-DFER [63], achieving a UAR gain of 1.97% and a WAR gain of 1.46%, underscoring its ability to better align the vision and language representations through the adapters and prompt learning.

Furthermore, as shown in Table 4, PE-CLIP demonstrates remarkable performance across various emotional categories on the DFEW dataset, further validating its robustness and effectiveness. Specifically, our method achieves 91.00% average accuracy on "happiness," the highest among all methods, benefiting from the distinct visual features and high representation of this emotion in the dataset. Similarly, for "sadness," "neutral," "angry," and "surprise," PE-CLIP consistently achieves high accuracy, demonstrating its ability to capture visually distinctive and high-intensity expressions. In more challenging categories, such as "fear" and "disgust," where data imbalance poses a significant challenge, PE-CLIP achieves superior results. For "fear," our model attains 45.12% average accuracy, marking a notable 8.68% improvement over the previous best method, IAL [30], reflecting its ability to capture nuanced temporal features in less Manuscript submitted to ACM

Table 3. Comparison of PE-CLIP with state-of-the-art methods on the DFEW and FERV39K datasets. The table highlights the Unweighted Average Recall (UAR) and Weighted Average Recall (WAR) achieved by each method, alongside their respective backbones and the number of tunable parameters (in millions).

| Method                          | Backbone        | Tunable Param (M)   | DFEW   | DFEW   | FERV39k   | FERV39k   |
|---------------------------------|-----------------|---------------------|--------|--------|-----------|-----------|
|                                 |                 |                     | UAR    | WAR    | UAR       | WAR       |
| EC-STFL (MM'20) [24]            | C3D / P3D       | 78                  | 45.35  | 56.51  | -         | -         |
| Former-DFER (MM'21) [66]        | Transformer     | 18                  | 53.69  | 65.70  | 37.20     | 46.85     |
| CEFLNet (IS'22) [36]            | ResNet-18       | 13                  | 51.14  | 65.35  | -         | -         |
| NR-DFERNet (ArXiv'22) [32]      | CNN-Transformer | -                   | 54.21  | 68.19  | 33.99     | 45.97     |
| STT (ArXiv'22) [39]             | ResNet-18       | -                   | 54.58  | 66.65  | 37.76     | 48.11     |
| DPCNet (MM'22) [55]             | ResNet-50       | -                   | 57.11  | 66.32  | -         | -         |
| EST (PR'23) [37]                | ResNet-18       | 43                  | 53.94  | 65.85  | -         | -         |
| Freq-HD (MM'23) [49]            | VGG13-LSTM      | -                   | 46.85  | 55.68  | 33.07     | 45.26     |
| LOGO-Former (ICASSP'23) [40]    | ResNet-18       | -                   | 54.21  | 66.98  | 38.22     | 48.13     |
| IAL (AAAI'23) [30]              | ResNet-18       | 19                  | 55.71  | 69.24  | 35.82     | 48.54     |
| AEN (CVPRW'23) [28]             | ResNet-18       | -                   | 56.66  | 69.37  | 38.18     | 47.88     |
| M3DFEL (CVPR'23) [53]           | ResNet-18-3D    | -                   | 56.10  | 69.25  | 35.94     | 47.67     |
| Dual-STI (IS'24) [33]           | ResNet-18       | -                   | 56.89  | 68.29  | 38.27     | 48.46     |
| DFER-CLIP (BMVC'23) [67]        | CLIP-ViT-B/32   | 90                  | 59.61  | 71.25  | 41.27     | 51.65     |
| CLIPER (ICME'24) [31]           | CLIP-ViT-B/16   | 88                  | 57.56  | 70.84  | 41.23     | 51.34     |
| EmoCLIP (FG'24) [14]            | CLIP-ViT-B/32   | -                   | 58.04  | 62.12  | 31.41     | 36.18     |
| DFLM (ICSP'24) [17]             | CLIP-ViT-B/32   | -                   | 59.77  | 71.40  | 41.25     | 51.31     |
| CLIP-Guided-DFER (IJCB'24) [63] | CLIP-ViT-B/32   | -                   | 60.85  | 72.58  | 41.43     | 51.83     |
| PE-CLIP (ours)                  | CLIP-ViT-B/16   | 9                   | 62.82  | 74.04  | 41.57     | 51.26     |

prominent emotions. Similarly, for the underrepresented "disgust," PE-CLIP reaches 15.17% average accuracy, achieving an 6.20% improvement over Dual-STI [33], further highlighting its effectiveness in handling both well-represented and challenging emotional categories.

Results on FERV39K: The performance comparison of PE-CLIP with existing methods on the FERV39K dataset is presented in Table 3. Our approach achieves a UAR of 41.57% and a WAR of 51.26%, demonstrating superior results compared to vision-only based methods, and competitive results, particularly against CLIP-based methods. Compared to CLIP-Guided-DFER, PE-CLIP shows a marginal UAR improvement of +0.14%, while WAR exhibits a slight decline of -0.57%, which may be attributed to the increased variability and complexity of emotional representations in FERV39K. Unlike DFEW, which features more clearly distinguishable expressions, FERV39K introduces fine-grained nuances and imbalanced class distributions that pose challenges for all existing methods. Despite these factors, PE-CLIP maintains competitive performance, demonstrating its robustness in handling dynamic expressions across different datasets. About Model Size Efficiency: While PE-CLIP achieves competitive performance, its efficiency remains a key distinguishing factor. As shown in Table 3, our approach requires only 9M trainable parameters, significantly fewer than most existing methods while maintaining high performance. Compared to vision-only methods, such as Former-DFER (18M), CEFLNet (13M), and IAL (19M), PE-CLIP reduces the trainable parameter count by nearly 50% while achieving superior results. This demonstrates the advantage of using vision-language alignment for dynamic expression recognition over purely vision-based approaches. Among CLIP-based methods, such as DFER-CLIP (90M) and CLIPER (88M), which require nearly 10× more trainable parameters, PE-CLIP offers a substantial reduction in trainable parameters, achieving an impressive 90% reduction. In summary, we can conclude that PE-CLIP achieves an optimal balance between Manuscript submitted to ACM

Table 4. Accuracy Comparison Among Various Emotion Categories on DFEW.

| Method                     | Tunable Param (M)   | Accuracy of Each Emotion   | Accuracy of Each Emotion   | Accuracy of Each Emotion   | Accuracy of Each Emotion   | Accuracy of Each Emotion   | Accuracy of Each Emotion   | DFEW   | DFEW   | DFEW   |
|----------------------------|---------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|----------------------------|--------|--------|--------|
|                            |                     | Hap.                       | Sad.                       | Neu.                       | Ang.                       | Sur.                       | Dis.                       | Fea.   | UAR    | WAR    |
| Former-DFER (MM'21) [66]   | 18                  | 84.05                      | 62.57                      | 67.52                      | 70.03                      | 56.43                      | 3.45                       | 31.78  | 53.69  | 65.70  |
| CEFLNet (IS'22) [36]       | 13                  | 84.00                      | 68.00                      | 67.00                      | 70.00                      | 52.00                      | 0.00                       | 17.00  | 51.14  | 65.35  |
| NR-DFERNet (ArXiv'22) [32] | -                   | 88.47                      | 64.84                      | 70.03                      | 75.09                      | 61.60                      | 0.00                       | 19.43  | 54.21  | 68.19  |
| STT (ArXiv'22) [39]        | -                   | 87.36                      | 67.90                      | 64.97                      | 71.24                      | 53.10                      | 3.49                       | 34.04  | 54.58  | 66.65  |
| EST (PR'23) [37]           | 43                  | 86.87                      | 66.58                      | 67.18                      | 71.84                      | 47.53                      | 5.52                       | 28.49  | 53.43  | 65.85  |
| IAL (AAAI'23) [30]         | 19                  | 87.95                      | 67.21                      | 70.10                      | 76.06                      | 62.22                      | 0.00                       | 36.44  | 55.71  | 69.24  |
| M3DFEL (CVPR'23) [53]      | -                   | 89.59                      | 68.38                      | 67.88                      | 74.24                      | 59.69                      | 0.00                       | 31.64  | 56.10  | 69.25  |
| Dual-STI (IS'24) [33]      | -                   | 87.65                      | 68.32                      | 67.55                      | 71.70                      | 57.93                      | 8.97                       | 36.14  | 55.71  | 69.24  |
| PE-CLIP (ours)             | 9                   | 91.00                      | 79.62                      | 71.94                      | 79.80                      | 85.10                      | 15.17                      | 45.12  | 62.82  | 74.04  |

parameter efficiency and performance, requiring fewer than 6% of the model's parameters to be trained while avoiding full fine-tuning. These results highlight the effectiveness of PE-CLIP's parameter-efficient design and its practicality for DFER.

## 4.4 Ablation Analysis

To gain insights into the effectiveness of the key components in PE-CLIP, we conducted a series of ablation studies on the DFEW dataset. The analysis begun with an assessment of the overall architecture. We then examined the contributions of the main components, including the proposed vision and textual adapters. Following this, we analyzed the impact of various temporal modeling techniques. Additionally, we analyzed how different reduction factor settings influence model performance and computational efficiency in terms of trainable parameters. Finally, we investigated the effect of textual prompting methods on alignment and overall performance. For consistency and clarity, all results are reported for fold 1 (fd1), aligning with prior studies [5, 7, 47].

Evaluation of the Overall Framework: Table 5 provides a detailed comparison of the performance of PE-CLIP overall framework and its key general components on the DFEW dataset. The baseline model, comprising frozen CLIP encoders with a single trainable vanilla adapter [22] integrated into the textual encoder after the MLP layers and class names as textual inputs, achieves a UAR of 49.82% and a WAR of 63.35% with only 0.8M trainable parameters. While effective in leveraging CLIP's pre-trained capabilities for generalizing to DFER, the baseline's performance is limited by its inability to fully capture temporal information and multimodal complexities. Adding lightweight adapters to both the vision and text encoders significantly enhances performance, achieving a UAR of 61.74% and a WAR of 74.64%. This improvement of 11.92% in UAR and 11.29% in WAR underscores the effectiveness of adapters in refining pre-trained features for DFER while maintaining computational efficiency. Finally, incorporating Multi-modal Prompt Learning (MaPLe) with AU-based descriptions into the framework yields further gains, with an improvement of 1.28% in UAR and 0.71% in WAR. This progression highlights the critical role of semantically rich textual prompts in enhancing vision-language alignment. These results validate the overall framework of PE-CLIP, emphasizing the important contributions of the adapters and prompt learning in achieving competitive performance on DFER with only 9M trainable parameters.

Impact of the Proposed Adapters in PE-CLIP: Table 6 shows the impact of different adapter configurations within PECLIP, demonstrating their individual and combined contributions to DFER. All experiments in this analysis incorporate AU-MaPLe prompts to maintain a consistent textual prompting strategy. In the first configuration, with a single Textual Adapter (TA) placed after the MLP layers, the model achieves a UAR of 53.64% and a WAR of 68.18%, utilizing 4M trainable parameters. This relatively lower performance highlights the limitations of relying solely on textual adaptation,

Manuscript submitted to ACM

Table 5. Performance Comparison of the Overall Framework Components on DFEW Dataset.

| Model                                | Params (M)   | DFEW   | DFEW   |
|--------------------------------------|--------------|--------|--------|
|                                      |              | UAR    | WAR    |
| Baseline                             | 0.8          | 49.82  | 63.35  |
| Baseline + Adapters                  | 6            | 61.74  | 74.64  |
| Baseline + Adapters + Prompts (Ours) | 9            | 63.02  | 75.35  |

as it inadequately aligns textual features with the visual features essential for DFER. Introducing a second textual adapter after the MHSA layers leads to a UAR increase to 55.43% (+1.79%), and a slight WAR decrease to 68.09% (-0.09%). This trade-off could be attributed to a disparity in how textual features align with the dataset's class distribution, where textual features improve recall across classes but lack complementary vision adapters, reducing the model's ability to generalize effectively to frequent emotions. Shifting the focus to vision adapters, a configuration incorporating a Shared Adapter (ShA) after the MHSA layers and a Temporal Dynamic Adapter (TDA) after the MLP layers yields substantial performance gains, achieving a UAR of 62.59% and a WAR of 74.43% with 8M trainable parameters. This represents a +7.16% UAR and +6.34% WAR improvement compared to the dual-text-adapter configuration, emphasizing the critical role of vision adapters in refining spatial features and capturing temporal dependencies. particularly through TDA's dynamic scaling mechanism, which prioritizes the most informative temporal features. However, the lack of semantic enrichment from textual embeddings limits the model's ability to capture finer-grained expression nuances. Introducing ShA across both text and visual encoders while retaining the TA adapter results in a UAR of 60.76% and a WAR of 72.70%, utilizing 7M trainable parameters. This configuration benefits from ShA's ability to effectively refine the extracted features in both encoders. However, the absence of TDA restricts its capability to fully capture temporal variations, leading to slightly lower performance than the previous configuration. Finally, integrating all adapters, TA, ShA, and TDA, achieves the best performance, with a UAR of 63.02% and a WAR of 75.35%, using 9M trainable parameters. Notably, adding TDA leads to a +2.26% UAR and +2.65% WAR increase compared to the configuration without it, highlighting the important role of the temporal modeling in DFER, where effectively capturing dynamic relationships across frames is crucial. These findings confirm the complementary nature of each adapter in PE-CLIP framework, allowing it to achieve good performance while maintaining efficiency with just 9M trainable parameters.

Table 6. Impact of Different Adapters on PE-CLIP Performance on the DFEW Dataset (TA: Textual Adapter, ShA: Shared Adapter, TDA: Temporal Dynamic Adapter).

| Text   | Text   | Video   | Video   | Params (M)   | DFEW   | DFEW   |
|--------|--------|---------|---------|--------------|--------|--------|
| TA     | ShA    | ShA     | TDA     | Params (M)   | UAR    | WAR    |
| ✓      | ✕      | ✕       | ✕       | 4            | 53.64  | 68.18  |
| ✓      | ✓      | ✕       | ✕       | 5            | 55.43  | 68.09  |
| ✕      | ✕      | ✓       | ✓       | 8            | 62.59  | 74.43  |
| ✓      | ✓      | ✓       | ✕       | 7            | 60.76  | 72.70  |
| ✓      | ✓      | ✓       | ✓       | 9            | 63.02  | 75.35  |

Impact of Dynamic Scaling in Temporal Dynamic Adapter (TDA): Table 7 evaluates the influence of dynamic scaling applied at different stages within the TDA adapter, demonstrating its importance in enhancing temporal modeling. Manuscript submitted to ACM

Without dynamic scaling, the TDA achieves a UAR of 62.10% and a WAR of 75.22%. While the GRU effectively captures temporal dependencies, the absence of frame-specific weighting limits the model's ability to adaptively emphasize salient temporal features, establishing this configuration as a baseline. Applying dynamic scaling at the input level before GRU processing improves UAR by 0.63% but slightly reduces WAR by 0.94%. The increase in UAR highlights an improved focus on underrepresented classes, as input-level scaling helps prioritize discriminative temporal patterns before they are modeled. However, the slight decrease in WAR suggests that early-stage scaling may disrupt the natural temporal coherence modeled by the GRU, leading to overemphasis on certain temporal variations. When applied directly to the GRU's output, dynamic scaling results in decreases of 0.48% in UAR and 0.55% in WAR, likely due to interference with the refined temporal dependencies captured by the GRU. Weighting at this stage alters the consistency of learned representations, reducing the effectiveness of the adaptation. The best performance is achieved when dynamic scaling is applied after the up-projection layer, yielding a UAR of 63.02% (+0.92%) and a WAR of 75.35% (+0.13%) compared to the baseline. This approach ensures adaptive weighting of the refined temporal features after dependencies are fully modeled, while effectively enhancing salient temporal cues and mitigating irrelevant or noisy variations. Across all configurations, the number of trainable parameters remains constant at 9M, as dynamic scaling introduces only a negligible computational overhead. These results highlight the efficiency and effectiveness of incorporating dynamic scaling into the TDA, enabling the model to achieve optimal performance without compromising its lightweight design.

Table 7. Impact of dynamic scale mechanism in TDA. (w/o: without, DS: dynamic Scale ).

| Setting                                  | Params (M)   | DFEW   | DFEW   |
|------------------------------------------|--------------|--------|--------|
|                                          |              | UAR    | WAR    |
| TDA w/o DS                               | 9            | 62.10  | 75.22  |
| TDA w/ Input-Level Scaling               | 9            | 62.73  | 74.28  |
| TDA w/ GRU Output Scaling                | 9            | 61.62  | 74.67  |
| TDA w/ Post-Up-Projection Scaling (Ours) | 9            | 63.02  | 75.35  |

Impact of Temporal Modeling Architectures on PE-CLIP Performance: Weevaluated the performance of PE-CLIP using different RNN-based temporal adapter configurations within TDA, as detailed in Table 8. The Vanilla Adapter, which lacks temporal modeling, achieves a UAR of 58.80% and a WAR of 72.23%, demonstrating its inability to capture sequential dependencies across frames. Introducing an RNN-based temporal adapter improves UAR to 62.18% (+3.38%) and WAR to 73.86% (+1.63%), demonstrating enhanced temporal modeling. However, its limited ability to balance shortand long-term dependencies restricts its effectiveness. The LSTM-based adapter, an advanced RNN variant with gated memory mechanisms, further improves WAR to 74.16% (+1.93%) but slightly reduces UAR to 61.29% (-0.89% compared to the RNN-based adapter). This suggests that LSTM's long-term dependency modeling benefits dominant classes while being slightly less sensitive to underrepresented ones. The GRU-based adapter, a computationally efficient alternative to LSTM, achieves the best performance, with a UAR of 63.02% (+4.22%) and WAR of 75.35% (+3.12%) compared to the baseline, outperforming the LSTM-based adapter by +1.73% in UAR and +1.19% in WAR. These results highlight GRU's efficiency in balancing computational cost and temporal accuracy due to its gated recurrent mechanism, making it particularly suitable for DFER.

Effect of Reduction Factor on Efficiency and Model Performance: Table 9 shows the impact of varying reduction factors on the efficiency and performance of PE-CLIP. The reduction factor determines the degree of dimensionality Manuscript submitted to ACM

Table 8. Performance Comparison of Temporal Adapter Configurations within TDA on DFEW.

| Temporal Adapter         | Params (M)   | DFEW   | DFEW   |
|--------------------------|--------------|--------|--------|
|                          |              | UAR    | WAR    |
| Vanilla Adapter[22]      | 9            | 58.80  | 72.23  |
| RNN-based Adapter        | 9            | 62.18  | 73.86  |
| LSTM-based Adapter       | 10           | 61.29  | 74.16  |
| GRU-based Adapter (Ours) | 9            | 63.02  | 75.35  |

reduction within the bottleneck layers of adapters, directly affecting both trainable parameters and recognition accuracy. With a reduction factor of 4, the model utilizes 17M trainable parameters, achieving a UAR of 61.39% and a WAR of 73.86%. While this setting effectively captures features, its higher parameter count reduces practicality for resource-constrained scenarios. Increasing the reduction factor to 8 reduces trainable parameters to 9M, while improving performance to a UAR of 63.02% (+1.63%) and a WAR of 75.35% (+1.49%) compared to the reduction factor of 4. This configuration strikes the best balance between dimensionality reduction and representation quality, demonstrating its suitability for DFER. Further increasing of the reduction factor to 16 lowers the trainable parameters to 6M but slightly decreases performance, with a UAR of 62.68% (-0.34%) and a WAR of 74.75% (-0.60%). This suggests that too much reduction constrains the adapters' ability to retain important temporal and spatial features, leading to performance degradation. Overall, a reduction factor of 8 offers the optimal trade-off, achieving a highly parameter-efficient design while maintaining robust performance, making it well-suited for DFER.

Table 9. Influence of reduction factor of adapters.

| Reduction Factor   | Params (M)   | DFEW   | DFEW   |
|--------------------|--------------|--------|--------|
|                    |              | UAR    | WAR    |
| 4                  | 17           | 61.39  | 73.86  |
| 8 (Ours)           | 9            | 63.02  | 75.35  |
| 16                 | 6            | 62.68  | 74.75  |

Impact of Textual Prompt: We analyzed the impact of different textual inputs and prompting mechanisms on the PE-CLIP's performance, as shown in Table 10. Using only class names (e.g., "Happiness", "Anger") the model achieves a UAR of 61.74 % and a WAR of 74.46%/. However, the lack of semantic richness limits the model's ability to capture nuanced expressions. Introducing learnable prompts via CoOp [70], which incorporates a generic learnable token into textual inputs, results in a performance decline of (-0.82%) UAR and (-1.54%) WAR compared to class names, highlighting its lack of task-specific guidance. Replacing class names with AU-based descriptions within the CoOp framework improves performance, yielding a +0.31% UAR and +0.81% WAR increase, demonstrating the value of richer semantic information from AUs. However, CoOp's generic token learning still restricts its effectiveness. A task-specific prompting approach using ChatGPT-generated descriptions [67] further enhances UAR by +1.63% and WAR by +0.21%, underscoring the importance of tailored prompts for textual-visual alignment. Finally, MaPLe with AU-based descriptions, which introduces learnable tokens for both textual and visual inputs, achieves the highest WAR (75.35%) and a UAR of (63.02%). Compared to CoOp with AU descriptions, MaPLe demonstrates a substantial improvement of +1.79% UAR and +1.62% WAR, highlighting the effectiveness of multi-modal prompting in dynamic Manuscript submitted to ACM

facial expression recognition. However, compared to ChatGPT-based prompting [67], MaPLe achieves a slightly lower UAR (-0.35%) but a higher WAR (+0.68%), suggesting that ChatGPT-based prompts better support underrepresented classes, whereas MaPLe with AU descriptions optimizes alignment for dominant classes, enhancing overall performance.

Table 10. Performance comparison of key components on the DFEW dataset.

| Setting                             | DFEW   | DFEW   |
|-------------------------------------|--------|--------|
|                                     | UAR    | WAR    |
| Class Names                         | 61.74  | 74.46  |
| CoOp (Generic Learnable Token) [70] | 60.92  | 72.92  |
| CoOp + AU Descriptions              | 61.23  | 73.73  |
| Learnable prompt by ChatGPT [68]    | 63.37  | 74.67  |
| MaPLe + AU Descriptions (Ours)      | 63.02  | 75.35  |

## 4.5 Visualization

Attention Visualization: To "see" the contributions of PE-CLIP components, we visualize (in Figure 3) the attention map of the last transformer block using the Gradient Attention Rollout technique, including sadness and anger. From top to bottom, the visualizations correspond to (1) the input (first row), (2) the baseline model (second row), (3) the baseline + ShA adapter (third row), and (4) the full PE-CLIP framework (Baseline + ShA + TDA) (fourth row). These visualizations show that PE-CLIP progressively refines attention allocation, enabling the model to focus on emotionrelevant facial regions while effectively capturing temporal variations across frames. For instance, In sadness , we observe distinct improvements by adding PE-CLIP components. The baseline model displays widely dispersed attention, often focusing on irrelevant areas such as the cheeks and forehead. Adding ShA to both vision and text encoders, refines this distribution, directing the focus toward the brows, eyes, and mouth, which are strongly associated with AU1 (Inner Brow Raiser) and AU15 (Lip Corner Depressor), important indicators of sadness. With TDA integration, the attention becomes further concentrated, reinforcing the importance of these regions over time and capturing subtle temporal variations essential for distinguishing sadness, particularly the progressive furrowing of the brows across frames. A similar trend is observed for anger , where the baseline model fails to localize important facial cues. Incorporating ShA shifts the attention toward the brows and jawline, aligning with AU4 (Brow Lowerer) and AU17 (Chin Raiser), key action units for anger. The TDA adapter further enhances this by allowing the model to track the increasing intensity of furrowed eyebrows and tightened lips over time, ensuring a more robust temporal understanding. These observations demonstrate that PE-CLIP effectively captures the dynamic transitions of facial expressions, refining attention to important regions and enhancing temporal consistency for robust DFER.

Feature Distribution Visualization: Figure 4 presents t-SNE (t-distributed stochastic neighbor embedding [51]) visualizations comparing the feature distributions of the baseline model (top row) and PE-CLIP (bottom row) across five folds of the DFEW dataset. In the baseline model, features for visually similar emotions, such as fear and surprise (both involving raised eyebrows) or disgust and anger (where both characterized by furrowed brows and tightened lips), exhibit significant overlap, leading to higher misclassification rates. Additionally, the baseline shows scattered and loosely clustered features, indicating limited temporal modeling and weak alignment between visual and textual modalities. In contrast, PE-CLIP demonstrates more well-separated and distinct clusters, reflecting its enhanced ability Manuscript submitted to ACM

Fig. 3. Attention visualization of our proposed PE-CLIP model. The figure presents attention maps for sadness and anger (left to right), showing how focus evolves across different model configurations. Each section includes original frames (first row), baseline model (second row), model with ShA adapters (third row), and full PE-CLIP with ShA and TDA (fourth row). Warmer colors indicate stronger attention, with PE-CLIP progressively refining focus on key facial regions, enhancing representation refinement (via ShA) and temporal modeling (via TDA).


**Image Summary:**
The figure presents a visual comparison of two sets of facial images and their corresponding heatmaps. **The main purpose of the figure is to illustrate the difference in facial appearance and the associated attention or feature maps between two groups of images**.

* The figure consists of two columns, each containing a set of facial images and their corresponding heatmaps.
* The top row of each column displays a sequence of facial images, showcasing variations in expression or appearance.
* Below the images, multiple rows of heatmaps are presented, which appear to represent the attention or feature maps generated by a deep learning model.
* The heatmaps exhibit a color gradient, ranging from blue (low intensity) to red (high intensity), indicating the relative importance or activation of different facial regions.

**Key observations and inferences**:

* The facial images in the left and right columns seem to have distinct characteristics, such as differences in skin tone, lighting, or expression.
* The heatmaps reveal that the model is focusing on specific regions of the face, such as the eyes, nose, and mouth.
* The patterns and intensity of the heatmaps vary between the two columns, suggesting that the model is capturing different features or attention patterns for each group of images.

**Overall, the figure provides a qualitative comparison of the facial images and their associated feature maps, highlighting the differences in appearance and attention between the two groups**.


Fig. 4. t-SNE Visualization of High-Level Feature Distributions on DFEW (fd1-5): baseline Model, PE-CLIP without adapters and prompt (Top row) vs. Proposed PE-CLIP model (Bottom row).


**Image Summary:**
The figure presents a collection of 2D scatter plots, arranged in a 2x5 grid, showcasing the distribution of data points across different conditions or models. 

* **Main Purpose:** The main purpose of the figure appears to be visualizing and comparing the clustering or distribution patterns of data points under various scenarios.
* **Overall Structure:** Each plot displays a set of data points, colored according to their class or cluster membership, scattered across a two-dimensional space defined by the x and y axes. 
* **Key Features:**
	+ The data points in each plot exhibit varying degrees of clustering, with some plots showing more defined groupings and others appearing more dispersed.
	+ The color scheme used across plots seems consistent, with different colors representing distinct classes or clusters.
	+ The x and y axes likely represent feature dimensions or reduced feature spaces, although specific labels are not provided.
* **Insights and Comparisons:**
	+ The top row of plots seems to display more dispersed and overlapping distributions, whereas the bottom row shows more defined and separated clusters.
	+ Certain plots exhibit symmetrical or asymmetrical distributions, suggesting differences in the underlying data structures or model performances.
	+ The figure facilitates visual comparisons across different conditions, allowing for the assessment of how data distributions change or improve across scenarios.

Overall, the figure provides a visual comparison of data distributions under different conditions, highlighting variations in clustering patterns and data organization.


to capture discriminative features. Emotions with strong visual cues ( happiness , anger , surprise ) exhibit well-defined clusters, while even challenging expressions like fear and disgust achieve improved separation. These visualizations further support the quantitative results of PE-CLIP and highlight the effectiveness of its temporal modeling (TDA) and feature refinement (ShA &amp; TA adapters) in generating semantically rich and discriminative representations.

## 5 Conclusion

In this paper, we proposed PE-CLIP, a parameter-efficient method that effectively extended CLIP for DFER by integrating lightweight adapters and multi-modal prompt learning to improve temporal modeling and feature refinement, while requiring only 9M trainable parameters without full fine-tuning of CLIP's encoders. The Temporal Dynamic Adapter (TDA), incorporating a GRU-based structure with dynamic scaling, allowed the model to adaptively emphasize significant temporal variations, while the Shared Adapter (ShA) facilitated efficient feature processing across both modalities. Manuscript submitted to ACM

Additionaly, we leveraged multi-modal prompts (MaPLe) and Action Unit (AU)-based descriptions, providing semantically rich textual guidance to further improve vision-language consistency in dynamic facial expression recognition. Experimental results on benchmark datasets demonstrated that PE-CLIP achieved competitive performance compared to state-of-the-art methods while maintaining a lightweight design, making it a parameter-efficient and practical solution for DFER. Ablation study shed light into the contributions of each component of our proposed model, particularly in enhancing temporal modeling, features refinement, and optimizing the representation learning. This work can be further extended e.g. by exploring self-supervised learning techniques to enhance the generalization capabilities and reduce reliance on labeled datasets. It is also of interest to consider a multi-modal deep fusion framework, integrating audio-based emotion cues (in addition to text and visual cues) to further improve the robustness of dynamic facial expression recognition.

## References

- [1] T. Ahonen, A. Hadid, and M. Pietikainen. 2006. Face Description with Local Binary Patterns: Application to Face Recognition. IEEE Transactions on Pattern Analysis and Machine Intelligence 28, 12 (2006), 2037-2041. doi:10.1109/TPAMI.2006.244
- [2] Dosovitskiy Alexey. 2020. An image is worth 16x16 words: Transformers for image recognition at scale. arXiv preprint arXiv: 2010.11929 (2020).
- [3] Zhixi Cai, Shreya Ghosh, Kalin Stefanov, Abhinav Dhall, Jianfei Cai, Hamid Rezatofighi, Reza Haffari, and Munawar Hayat. 2023. Marlin: Masked autoencoder for facial video representation learning. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition . 1493-1504.
- [4] Joyati Chattopadhyay, Souvik Kundu, Arpita Chakraborty, and Jyoti Sekhar Banerjee. 2020. Facial expression recognition for human computer interaction. New Trends in Computational Vision and Bio-inspired Computing: Selected works presented at the ICCVBIC 2018, Coimbatore, India (2020), 1181-1192.
- [5] Haodong Chen, Haojian Huang, Junhao Dong, Mingzhe Zheng, and Dian Shao. 2024. Finecliper: Multi-modal fine-grained clip for dynamic facial expression recognition with adapters. In Proceedings of the 32nd ACM International Conference on Multimedia . 2301-2310.
- [6] Shoufa Chen, Chongjian Ge, Zhan Tong, Jiangliu Wang, Yibing Song, Jue Wang, and Ping Luo. 2022. Adaptformer: Adapting vision transformers for scalable visual recognition. Advances in Neural Information Processing Systems 35 (2022), 16664-16678.
- [7] Yin Chen, Jia Li, Shiguang Shan, Meng Wang, and Richang Hong. 2024. From static to dynamic: Adapting landmark-aware image models for facial expression recognition in videos. IEEE Transactions on Affective Computing (2024).
- [8] Kyunghyun Cho, Bart Van Merriënboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk, and Yoshua Bengio. 2014. Learning phrase representations using RNN encoder-decoder for statistical machine translation. arXiv preprint arXiv:1406.1078 (2014).
- [9] Junyoung Chung, Caglar Gulcehre, KyungHyun Cho, and Yoshua Bengio. 2014. Empirical evaluation of gated recurrent neural networks on sequence modeling. arXiv preprint arXiv:1412.3555 (2014).
- [10] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, et al. 2020. An image is worth 16x16 words: Transformers for image recognition at scale. arXiv preprint arXiv:2010.11929 (2020).
- [11] Shichuan Du, Yong Tao, and Aleix M Martinez. 2014. Compound facial expressions of emotion. Proceedings of the national academy of sciences 111, 15 (2014), E1454-E1462.
- [12] Paul Ekman and Erika L Rosenberg. 1997. What the face reveals: Basic and applied studies of spontaneous expression using the Facial Action Coding System (FACS) . Oxford University Press, USA.
- [13] Yin Fan, Xiangju Lu, Dian Li, and Yuanliu Liu. 2016. Video-based emotion recognition using CNN-RNN and C3D hybrid networks. In Proceedings of the 18th ACM International Conference on Multimodal Interaction (Tokyo, Japan) (ICMI '16) . Association for Computing Machinery, New York, NY, USA, 445-450. doi:10.1145/2993148.2997632
- [14] Niki Maria Foteinopoulou and Ioannis Patras. 2024. Emoclip: A vision-language method for zero-shot video facial expression recognition. In 2024 IEEE 18th International Conference on Automatic Face and Gesture Recognition (FG) . IEEE, 1-10.
- [15] Akash Ghosh, Arkadeep Acharya, Raghav Jain, Sriparna Saha, Aman Chadha, and Setu Sinha. 2024. Clipsyntel: clip and llm synergy for multimodal question summarization in healthcare. In Proceedings of the AAAI Conference on Artificial Intelligence , Vol. 38. 22031-22039.
- [16] Shreyank N Gowda, Boyan Gao, and David A Clifton. 2024. Fe-adapter: Adapting image-based emotion classifiers to videos. In 2024 IEEE 18th International Conference on Automatic Face and Gesture Recognition (FG) . IEEE, 1-6.
- [17] Yitao Han and Qiming Li. 2024. DFLM: A Dynamic Facial-Language Model Based on CLIP. In 2024 9th International Conference on Intelligent Computing and Signal Processing (ICSP) . 1132-1137. doi:10.1109/ICSP62122.2024.10743836
- [18] Ethan Harris, Antonia Marcu, Matthew Painter, Mahesan Niranjan, Adam Prügel-Bennett, and Jonathon Hare. 2020. Fmix: Enhancing mixed sample data augmentation. arXiv preprint arXiv:2002.12047 (2020).

- [19] Junxian He, Chunting Zhou, Xuezhe Ma, Taylor Berg-Kirkpatrick, and Graham Neubig. 2021. Towards a unified view of parameter-efficient transfer learning. arXiv preprint arXiv:2110.04366 (2021).
- [20] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. Deep residual learning for image recognition. In Proceedings of the IEEE conference on computer vision and pattern recognition . 770-778.
- [21] S Hochreiter. 1997. Long Short-term Memory. Neural Computation MIT-Press (1997).
- [22] Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin De Laroussilhe, Andrea Gesmundo, Mona Attariyan, and Sylvain Gelly. 2019. Parameter-efficient transfer learning for NLP. In International conference on machine learning . PMLR, 2790-2799.
- [23] Menglin Jia, Luming Tang, Bor-Chun Chen, Claire Cardie, Serge Belongie, Bharath Hariharan, and Ser-Nam Lim. 2022. Visual prompt tuning. In European Conference on Computer Vision . Springer, 709-727.
- [24] Xingxun Jiang, Yuan Zong, Wenming Zheng, Chuangao Tang, Wanchuang Xia, Cheng Lu, and Jiateng Liu. 2020. Dfew: A large-scale database for recognizing dynamic facial expressions in the wild. In Proceedings of the 28th ACM international conference on multimedia . 2881-2889.
- [25] Xing Jin, Xulin Song, Xiyin Wu, and Wenzhu Yan. 2024. Transformer embedded spectral-based graph network for facial expression recognition. International Journal of Machine Learning and Cybernetics 15, 6 (2024), 2063-2077.
- [26] Deepanshu Khanna, Neeru Jindal, Prashant Singh Rana, and Harpreet Singh. 2024. Enhanced spatio-temporal 3D CNN for facial expression classification in videos. Multimedia Tools and Applications 83, 4 (2024), 9911-9928.
- [27] Muhammad Uzair Khattak, Hanoona Rasheed, Muhammad Maaz, Salman Khan, and Fahad Shahbaz Khan. 2023. Maple: Multi-modal prompt learning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition . 19113-19122.
- [28] Bokyeung Lee, Hyunuk Shin, Bonhwa Ku, and Hanseok Ko. 2023. Frame level emotion guided dynamic facial expression recognition with emotion grouping. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition . 5681-5691.
- [29] Jiyoung Lee, Sunok Kim, Seungryong Kim, and Kwanghoon Sohn. 2020. Multi-Modal Recurrent Attention Networks for Facial Expression Recognition. IEEE Transactions on Image Processing 29 (2020), 6977-6991. doi:10.1109/TIP.2020.2996086
- [30] Hanting Li, Hongjing Niu, Zhaoqing Zhu, and Feng Zhao. 2023. Intensity-aware loss for dynamic facial expression recognition in the wild. In Proceedings of the AAAI Conference on Artificial Intelligence , Vol. 37. 67-75.
- [31] Hanting Li, Hongjing Niu, Zhaoqing Zhu, and Feng Zhao. 2024. Cliper: A unified vision-language framework for in-the-wild facial expression recognition. In 2024 IEEE International Conference on Multimedia and Expo (ICME) . IEEE, 1-6.
- [32] Hanting Li, Mingzhe Sui, Zhaoqing Zhu, et al. 2022. Nr-dfernet: Noise-robust network for dynamic facial expression recognition. arXiv preprint arXiv:2206.04975 (2022).
- [33] Min Li, Xiaoqin Zhang, Chenxiang Fan, Tangfei Liao, and Guobao Xiao. 2024. Dual-STI: Dual-path Spatial-Temporal Interaction Learning for Dynamic Facial Expression Recognition. Information Sciences (2024), 120953.
- [34] Kun-Yu Lin, Henghui Ding, Jiaming Zhou, Yu-Ming Tang, Yi-Xing Peng, Zhilin Zhao, Chen Change Loy, and Wei-Shi Zheng. 2024. Rethinking clip-based video learners in cross-domain open-vocabulary action recognition. arXiv preprint arXiv:2403.01560 (2024).
- [35] Yuanyuan Liu, Wei Dai, Chuanxu Feng, Wenbin Wang, Guanghao Yin, Jiabei Zeng, and Shiguang Shan. 2022. Mafw: A large-scale, multi-modal, compound affective database for dynamic facial expression recognition in the wild. In Proceedings of the 30th ACM International Conference on Multimedia . 24-32.
- [36] Yuanyuan Liu, Chuanxu Feng, Xiaohui Yuan, Lin Zhou, Wenbin Wang, Jie Qin, and Zhongwen Luo. 2022. Clip-aware expressive feature learning for video-based facial expression recognition. Information Sciences 598 (2022), 182-195.
- [37] Yuanyuan Liu, Wenbin Wang, Chuanxu Feng, Haoyu Zhang, Zhe Chen, and Yibing Zhan. 2023. Expression snippet transformer for robust video-based facial expression recognition. Pattern Recognition 138 (2023), 109368.
- [38] Steven R Livingstone and Frank A Russo. 2018. The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English. PloS one 13, 5 (2018), e0196391.
- [39] Fuyan Ma, Bin Sun, and Shutao Li. 2022. Spatio-temporal transformer for dynamic facial expression recognition in the wild. arXiv preprint arXiv:2205.04749 (2022).
- [40] Fuyan Ma, Bin Sun, and Shutao Li. 2023. Logo-former: Local-global spatio-temporal transformer for dynamic facial expression recognition. In ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) . IEEE, 1-5.
- [41] Haposan Vincentius Manalu and Achmad Pratama Rifai. 2024. Detection of human emotions through facial expressions using hybrid convolutional neural network-recurrent neural network algorithm. Intelligent Systems with Applications 21 (2024), 200339.
- [42] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. 2021. Learning transferable visual models from natural language supervision. In International conference on machine learning . PMLR, 8748-8763.
- [43] Weihong Ren, Yu Gao, Zhi Han, Zhiyong Wang, Jiaole Wang, Honghai Liu, et al. 2024. Facial Expression Monitoring via Fine-Grained Vision-Language Alignment. IEEE Transactions on Automation Science and Engineering (2024).
- [44] Ibtissam Saadi, Douglas W Cunningham, Taleb-Ahmed Abdelmalik, Abdenour Hadid, and Yassin El Hillali. 2023. Driver's facial expression recognition: A comprehensive survey. Expert Systems with Applications (2023), 122784.
- [45] Ibtissam Saadi, Abdenour Hadid, Douglas W. Cunningham, Abdelmalik Taleb-Ahmed, and Yassin El Hillali. 2025. Leveraging Vision Language Models for Facial Expression Recognition in Driving Environment. In Sensor-Based Activity Recognition and Artificial Intelligence , Orhan Konak, Bert Arnrich, Gerald Bieber, Arjan Kuijper, and Sebastian Fudickar (Eds.). Springer Nature Switzerland, Cham, 81-93.

Manuscript submitted to ACM

- [46] Karen Simonyan. 2014. Very deep convolutional networks for large-scale image recognition. arXiv preprint arXiv:1409.1556 (2014).
- [47] Licai Sun, Zheng Lian, Bin Liu, and Jianhua Tao. 2023. Mae-dfer: Efficient masked autoencoder for self-supervised dynamic facial expression recognition. In Proceedings of the 31st ACM International Conference on Multimedia . 6110-6121.
- [48] Licai Sun, Zheng Lian, Jianhua Tao, Bin Liu, and Mingyue Niu. 2020. Multi-modal continuous dimensional emotion recognition using recurrent neural network and self-attention mechanism. In Proceedings of the 1st international on multimodal sentiment analysis in real-life media challenge and workshop . 27-34.
- [49] Zeng Tao, Yan Wang, Zhaoyu Chen, Boyang Wang, Shaoqi Yan, Kaixun Jiang, Shuyong Gao, and Wenqiang Zhang. 2023. Freq-hd: An interpretable frequency-based high-dynamics affective clip selection method for in-the-wild facial expression recognition in videos. In Proceedings of the 31st ACM International Conference on Multimedia . 843-852.
- [50] Du Tran, Lubomir Bourdev, Rob Fergus, Lorenzo Torresani, and Manohar Paluri. 2015. Learning Spatiotemporal Features with 3D Convolutional Networks. In 2015 IEEE International Conference on Computer Vision (ICCV) . 4489-4497. doi:10.1109/ICCV.2015.510
- [51] Laurens Van der Maaten and Geoffrey Hinton. 2008. Visualizing data using t-SNE. Journal of machine learning research 9, 11 (2008).
- [52] Hanyang Wang, Bo Li, Shuang Wu, Siyuan Shen, Feng Liu, Shouhong Ding, and Aimin Zhou. 2023. Rethinking the Learning Paradigm for Dynamic Facial Expression Recognition. In 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) . 17958-17968. doi:10.1109/CVPR52729. 2023.01722
- [53] Hanyang Wang, Bo Li, Shuang Wu, Siyuan Shen, Feng Liu, Shouhong Ding, and Aimin Zhou. 2023. Rethinking the learning paradigm for dynamic facial expression recognition. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition . 17958-17968.
- [54] Yan Wang, Yixuan Sun, Yiwen Huang, Zhongying Liu, Shuyong Gao, Wei Zhang, Weifeng Ge, and Wenqiang Zhang. 2022. Ferv39k: A large-scale multi-scene dataset for facial expression recognition in videos. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition . 20922-20931.
- [55] Yan Wang, Yixuan Sun, Wei Song, Shuyong Gao, Yiwen Huang, Zhaoyu Chen, Weifeng Ge, and Wenqiang Zhang. 2022. Dpcnet: Dual path multi-excitation collaborative network for facial expression representation learning in videos. In Proceedings of the 30th ACM International Conference on Multimedia . 101-110.
- [56] Xiaohan Xia and Dongmei Jiang. 2023. HiT-MST: Dynamic facial expression recognition with hierarchical transformers and multi-scale spatiotemporal aggregation. Information Sciences 644 (2023), 119301.
- [57] Yi Xin, Junlong Du, Qiang Wang, Zhiwen Lin, and Ke Yan. 2024. Vmt-adapter: Parameter-efficient transfer learning for multi-task dense scene understanding. In Proceedings of the AAAI Conference on Artificial Intelligence , Vol. 38. 16085-16093.
- [58] Yinghui Xing, Qirui Wu, De Cheng, Shizhou Zhang, Guoqiang Liang, Peng Wang, and Yanning Zhang. 2023. Dual modality prompt tuning for vision-language pre-trained model. IEEE Transactions on Multimedia (2023).
- [59] Taojiannan Yang, Yi Zhu, Yusheng Xie, Aston Zhang, Chen Chen, and Mu Li. 2023. Aim: Adapting image models for efficient video action recognition. arXiv preprint arXiv:2302.03024 (2023).
- [60] Xiangpeng Yang, Linchao Zhu, Xiaohan Wang, and Yi Yang. 2024. DGL: Dynamic Global-Local Prompt Tuning for Text-Video Retrieval. In Proceedings of the AAAI Conference on Artificial Intelligence , Vol. 38. 6540-6548.
- [61] Chenyang Yu, Xuehu Liu, Yingquan Wang, Pingping Zhang, and Huchuan Lu. 2024. TF-CLIP: Learning text-free CLIP for video-based person re-identification. In Proceedings of the AAAI Conference on Artificial Intelligence , Vol. 38. 6764-6772.
- [62] Hongyi Zhang. 2017. mixup: Beyond empirical risk minimization. arXiv preprint arXiv:1710.09412 (2017).
- [63] Junliang Zhang, Xu Liu, Yu Liang, Xiaole Xian, Weicheng Xie, Linlin Shen, and Siyang Song. 2024. CLIP-Guided Bidirectional Prompt and Semantic Supervision for Dynamic Facial Expression Recognition. In 2024 IEEE International Joint Conference on Biometrics (IJCB) . 1-10. doi:10.1109/IJCB62174. 2024.10744485
- [64] Xiaoqin Zhang, Min Li, Sheng Lin, Hang Xu, and Guobao Xiao. 2023. Transformer-based multimodal emotional perception for dynamic facial expression recognition in the wild. IEEE Transactions on Circuits and Systems for Video Technology (2023).
- [65] Xing Zhang, Lijun Yin, Jeffrey F Cohn, Shaun Canavan, Michael Reale, Andy Horowitz, Peng Liu, and Jeffrey M Girard. 2014. Bp4d-spontaneous: a high-resolution spontaneous 3d dynamic facial expression database. Image and Vision Computing 32, 10 (2014), 692-706.
- [66] Zengqun Zhao and Qingshan Liu. 2021. Former-dfer: Dynamic facial expression recognition transformer. In Proceedings of the 29th ACM International Conference on Multimedia . 1553-1561.
- [67] Zengqun Zhao and Ioannis Patras. 2023. Prompting visual-language models for dynamic facial expression recognition. arXiv preprint arXiv:2308.13382 (2023).
- [68] Zengqun Zhao and Ioannis Patras. 2023. Prompting Visual-Language Models for Dynamic Facial Expression Recognition. In 34th British Machine Vision Conference 2023, BMVC 2023, Aberdeen, UK, November 20-24, 2023 . BMVA. https://papers.bmvc2023.org/0098.pdf
- [69] Kaiyang Zhou, Jingkang Yang, Chen Change Loy, and Ziwei Liu. 2022. Conditional prompt learning for vision-language models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition . 16816-16825.
- [70] Kaiyang Zhou, Jingkang Yang, Chen Change Loy, and Ziwei Liu. 2022. Learning to prompt for vision-language models. International Journal of Computer Vision 130, 9 (2022), 2337-2348.
- [71] Xin Zhou, Dingkang Liang, Wei Xu, Xingkui Zhu, Yihan Xu, Zhikang Zou, and Xiang Bai. 2024. Dynamic Adapter Meets Prompt Tuning: ParameterEfficient Transfer Learning for Point Cloud Analysis. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition . 14707-14717.
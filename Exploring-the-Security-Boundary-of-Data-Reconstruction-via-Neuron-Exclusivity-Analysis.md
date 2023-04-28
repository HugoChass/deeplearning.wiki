Hugo Chassagnette 4770897

# Introduction
Supervised learning combined with neural networks is a powerful classification tool. However, training such models in a distributed fasion leaves them prone to data reconstruction attacks. With the increasing use of this type of algorithm in our time this raises an important concern about privacy insecurity. In order to try and prevent the breaching of privacy by malicious attackers, it is important to obtain a better understanding of the vulnerabilities of neural networks. For this reason it will be attempted to reconstruct the results from a paper proposing a novel algorithm for data reconstruction.

# Paper 
In a recent paper authored by researchers from the School of Computer Science of Fudan University in China, a new data reconstruction attack has been proposed that has shown to have high reconstruction accuracy compared to other attacks when certain criteria are met (Fig 6.). In this blog, we will try to reproduce some results using the proposed reconstruction technique. The method that is presented in this paper relies on the neural networks having specific vulnerabilities which can be exploited by attackers. More specifically the method requires the presence of Exclusively Activated Neurons (ExANs) which are neurons in the neural network that are only activated for a single training sample in a batch.

![retinamnist](https://user-images.githubusercontent.com/62014029/235187841-a2e6d3c6-c92c-415b-9174-4ad84c27cd9f.PNG)

# Code

## Set up
Before implementing the new data reconstruction technique, we needed to load in the samples and labels of the RetinaMNIST dataset and build an actual model to apply the algorithm to. Importing the RetinaMNIST dataset was straightforward because of the “getting_started.ipynb” file (https://github.com/MedMNIST/MedMNIST/blob/main/examples/getting_started.ipynb). Most of the code is straight from that file apart from a few parameter tweaks. After setting up the dataset, we initiliazed a model with PyTorch that has the same architecture as the one in the paper. It consists of three layers with respective depths of 3x28x28, 512 and 5 with a ReLU layer inbetween two linear layers. Just as in the results of Fig. 6, a batch size of 8 was used in both training and testing. Since we didn’t need an accurate model to reproduce the results, no hyperparameter tuning was performed. The model testing part only functioned as a check to see if the model was implemented correctly. 

## Interpretation of the Algorithm
The algorithm consists of three parts Algorithm 1, Algorithm 2, and Algorithm 3, and is explained in the paper through text and pseudo-code. In this section, we would like to present briefly how the algorithms work and discuss the assumptions we made while implementing the algorithms. Additionally, we like to point out certain parts of the algorithm that were not clarified enough in the text in our opinion. 

### Algorithm 1
The first algorithm is used to create the loss vectors as well as create a list of the neurons that are ExANs in the last ReLU activated layer. The only input necessary is the average gradient of the weights of the last layer. Essentially, by using the gradients a list of ExANs is generated. This is done by comparing values of gradient ratios and checking whether repetitions appear. This process of comparison can be better understood by looking at figure 3:

![repetitive](https://user-images.githubusercontent.com/62014029/235198008-ca56b261-b390-4ff1-90c3-aab9ef8669e6.PNG)


Algorithm 2 is then used to infer the exact label from the loss vector, from this it is then possible to estimate an upper bound for the feasible range of the loss vector of the first label for each sample. This is then used to calculate each loss vector for all samples and all labels.

#### Assumptions/Difficulties
In line 4 of Algorithm 1, the pseudo-code instructs to find all disjoint index groups only based on r<sub>2</sub>. However, no explanation is provided on why only r<sub>2</sub> is considered, and not the remaining ratios up to K. Moreover, M is referred to as the batch size in the pseudo code and in equation 1. According to our preliminary results and intuition, the M referred to in line 4 is not the same M as the one used in equation 1. M in line 4 seems to be referring to the inferred batch size determined in this line, which might not necessarily be equal to the actual batch size. 

### Algorithm 2

The second algorithm simply reconstructs the exact label based on the loss vector that is found using Algorithm 1. This simply checks if the vector possesses a negative value and returns its index if not it will return 1.

#### Assumptions/Difficulties
Line 12 of Algorithm 1 instructs to input the gradients of the ExAN neurons in the last layer into Algorithm 2. Technically, this input is the same as the output of B1, and is therefore not possible to use in algorithm B2. We interpreted this input as the just calculated ratios between gradients in line 8.

### Algorithm 3
Finally Algorithm 3 uses the index sets of the ExANs and the loss vector found with Algorithm 1 as well as the gradients for each layer in order to reconstruct the activation patterns of the neural network. This is an iterative process that start from the last ReLU activated layer, for which we know the ExANs, to find the ExANs and activation patterns of the previous layers. With this knowledge it is possible to infer the activation patterns of the previous layer, this is better illustrated in figure 2:

![net](https://user-images.githubusercontent.com/62014029/235201725-369a2d9f-954e-405a-9414-665551626738.PNG)


#### Assumptions/Difficulties
Line 7 could be interpreted in multiple ways because it doesn’t specify what to do when the stated condition is met. In the text, it was mentioned the ReLU function is implemented as a diagonal matrix that is multiplied by the logits, which in turn, activates the logits. The authors mention that because it is assumed that the j-th column of G<sub>H</sub> only relates to sample m, we can deduce the ones and zeros in the diagonal matrix. This is possible because a differentiated ReLU function w.r.t. logit, outputs zero when not activated, and one when it is activated. Although it is hinted in the text, a brief if statement in the pseudo-code would help the reader. Furthermore, it is not mentioned when a value qualifies as zero, i.e. no tolerance is given. This is important because the entries of the diagonal fully depend on it. 

In line 12 of Algorithm 3, I<sub>dH</sub> is mentioned, however, no further explanation is given on what exactly I<sub>dH</sub> is or represents. In line 10, I<sub>cur</sub> has been calculated, so it would be reasonable to assume that these I’s relate. From the equation in line 12, we can conclude that the dimensions of I<sub>dH</sub> must be compatible with D<sub>m_H</sub> for matrix multiplication, and satisfy the dimensions left and right of the equal sign. Therefore, I<sub>dH</sub> must be 512x512, which is also indicated by "dH" as the depth of the H-th layer. The just calculated I<sub>cur</sub> in line 10 doesn’t necessarily have these specified dimensions, as a consequence, a translation between the two different I’s is needed. No explanation has been found in the text for this relation. We interpreted I<sub>dH</sub> as a diagonal matrix where the positions of EXANs correspond to ones, and the rest to zero. These positions can be inferred from I<sub>cur</sub>. In this interpretation, the equation could be solved for D<sub>m_H</sub> by checking on what index the left-hand side equals the right-hand side, and on that corresponding index, a one is added in the D<sub>m_H</sub> matrix. 

# Conclusion
This reproducibility project proved to be quite difficult and clearly highlights the issues that come with attempting to reproduce a deep learning paper. This paper presented a novel way of generating the input given to a neural network by only using the gradients of the network. However, the focus of the paper is much more on the effectiveness of this new method rather than presenting in detail how the proposed method works. The explanations on the algorithm are quite minimal and solely present an overview leaving the reader with the impression of a very complex algorithm. Additionally, due to the lack of clear instructions for parts of the algorithm, the method created relies on the presence of at least 2 ExANs for each samples in the batch. This is a very unlikely occurrence in the used dataset and model as is explained in the paper. All of these aspects do align with a current trend of very complex deep learning papers being released with very minimal information on the methods employed.

We believe to have correctly implemented the algorithm to the best of our ability, however our group has been unsuccessful in obtaining a neural network that fits the requirement for this algorithm to work. Additionally the current model on which the algorithm is employed has a very low chance of containing ExANs after training. Due to this we recommend anyone looking into this to first identify a network which contains many ExANs in order to verify the functioning of the algorithm. After using this to verify that the algorithm works as intended it will be possible to employ it on models such as RetinaMNIST where there is only a tiny chance of enough ExANs occuring for the algorithm to work.


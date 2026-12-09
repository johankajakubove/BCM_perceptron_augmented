# Key literature

## Key articles

### Bienenstock, Cooper, Munro (1982): Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex
*Journal of Neuroscience* 2(1), 32–48. [doi:10.1523/JNEUROSCI.02-01-00032.1982](https://doi.org/10.1523/JNEUROSCI.02-01-00032.1982)

The original BCM rule. A synapse is potentiated when postsynaptic activity is above a threshold
and depressed when it is below. The threshold slides with the neuron's average activity
(θ = ⟨y²⟩), which keeps the weights from growing without bound.
**Relevance:** the basis of our modulation function ψ and its sliding threshold λ⟨δ²⟩_τ.

### Squadrani, Curti, Giampieri, Remondini, Blais, Castellani (2022): Effectiveness of Biologically Inspired Neural Network Models in Learning and Patterns Memorization
*Entropy* 24, 682. [doi:10.3390/e24050682](https://doi.org/10.3390/e24050682)

Combines BCM with the Adam optimizer. The learning is unsupervised (not a perceptron): the weights
are trained on MNIST exactly by the BCM rule, and on every mini-batch Adam is applied to the
weight change given by BCM instead of to a gradient. The goal is better convergence efficiency,
but the results are analysed mainly through selectivity (how strongly each neuron responds to
particular inputs) and an overlap index (whether neurons learn the same samples). Convergence is
judged only by whether the BCM modification threshold converged.
**Relevance:** an example of BCM in a modern machine-learning setting. Unlike our model, BCM
drives the weights directly and without supervision, instead of modulating backpropagation.

### Torres-Alegre, Fombellida, Piñuela-Izquierdo, Andina (2015): Artificial Metaplasticity: Application to MIT-BIH Arrhythmias Database
*IWINAC 2015*, LNCS 9107, pp. 133–142, Springer.

Builds on the Artificial Metaplasticity MLP (AMMLP), which changes the learning rate before each
weight update. The learning rate comes from a fixed Gaussian distribution of the input data,
centred on the most usual input. Rare inputs carry more information, so they get a larger
learning rate. The paper compares it with AMMLP2, an output version where the distribution is
built from the errors of each sample, so unsure or wrong outputs make bigger steps. Both are
applied to cardiac arrhythmia classification: AMMLP2 reaches the best accuracy, while AMMLP1
learns the fastest.
**Relevance:** the authors share our goal of general improvement through the biological
metaplasticity principle. As in our model, weights that are already very active find it harder
to strengthen, while quiet ones learn easily, which BCM models with its moving threshold θ_M.
AMMLP2, which works from the error, is close to our ψ₂ = |δ| − λ⟨δ²⟩_τ.

## Methods for analysing weights

### Agrawal, Tendle, Sikka, Singh, Kayid (2020): Investigating Learning in Deep Neural Networks using Layer-Wise Weight Change
[arXiv:2011.06735](https://arxiv.org/abs/2011.06735)

Measures how much each layer learns as the relative weight change: the sum of how much the
weights in a layer changed during one epoch, divided by the sum of the weight magnitudes in
that layer. This number is plotted for each layer over the course of training.
**Relevance:** so far we plot all weights of a small network in one graph and print their
statistics (mean, variance, maximum, minimum). With this measure we could plot learning per neuron,
or per group of weights that share one ψ value, and highlight the moment they cross the threshold.

### Lan, Liu, Zhou, Yosinski (2019): LCA: Loss Change Allocation for Neural Network Training
*NeurIPS 2019*. [arXiv:1909.01440](https://arxiv.org/abs/1909.01440)

Allocates the change in loss to individual weights. For each weight, LCA is its gradient
multiplied by how much the weight changed. The result is shown as a pixel map (Figure 2):
green means the weight change helped decrease the loss, red means it made the loss worse.
**Relevance:** not yet decided if we will use it. It could be an interesting comparison of
weights before and after crossing the threshold, once we consider them saturated. Without
reducing the learning rate, we would expect those weights to be red.

## Further reading

- Kingma, Ba (2015): Adam: A Method for Stochastic Optimization. ICLR 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
- Benušková, Diamond, Ebner (1994): Dynamic synaptic modification threshold: computational model of experience-dependent plasticity in adult rat barrel cortex. *PNAS* 91(11), 4791–4795. [doi:10.1073/pnas.91.11.4791](https://doi.org/10.1073/pnas.91.11.4791)
- Zenke, Gerstner (2017): Hebbian plasticity requires compensatory processes on multiple timescales. *Phil. Trans. R. Soc. B* 372, 20160259. [doi:10.1098/rstb.2016.0259](https://doi.org/10.1098/rstb.2016.0259)
- Laborieux, Ernoult, Hirtzlin, Querlioz (2021): Synaptic metaplasticity in binarized neural networks. *Nature Communications*. [doi:10.1038/s41467-021-22768-y](https://doi.org/10.1038/s41467-021-22768-y)
- Man, Damasio, Neven (2022): Need is All You Need: Homeostatic Neural Networks Adapt to Concept Shift. [arXiv:2205.08645](https://arxiv.org/abs/2205.08645)
- Leon (2026): Biologically Inspired Mechanisms for Facilitating Grokking in Multilayer Perceptrons. [arXiv:2608.28184](https://arxiv.org/abs/2608.28184)

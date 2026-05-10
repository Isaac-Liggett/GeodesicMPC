# World Model Differential Control

**Premise**\
This document serves as a full account of my differential controller concept based on world models and geodesic following through learned neural manifolds. 

## Introduction

Current AI research on motion planning and interaction with the environment is gradually moving towards world models (world dynamics models). I have been particularly inspired by the works of Yann LeCun and Google Deepmind in this area but have found what I believe to be limitations in their approach. Dreamer in particular plans in a latent space which makes complete sense but treats planning as a random path finding process by trying many probable trajectories and training an agent on those 'imagined' futures. This idea is well placed in probability theory but I believe there is an underlying geometric relationship between states, actions and state transitions which can be leveraged during planning. 

## Setup

Consider a world model $w: (s, a) \rightarrow s' $ where $s$ is the current state and $a$ is a current performed action. The world model predicts the next state given the current state and performed action. Ideally these states and potentially actions will be some latent representation but for the purposes of this theory doesn't matter.

For the purposes of this theory I will be making the following assumptions:
- The world model is a perfect dynamics model analogous to the environment itself
- The environment is fully deterministic

## Deriving actions from the world model

I was playing around with equations and came up with an interesting little derivation which is somewhat trivial but got me thinking. 

The world model gives us the equation:
$$ w(s, a) = s' \quad \text{where } a \text{ is an action derived from a policy } \pi $$

The policy is an important part of this derivation and is well studied in reinforcement learning, serving as the central object that is learned. In this derivation I aim to use the policy implicitly.

We can plug the policy into the world model as such:
$$ w(s, \pi(s)) = s' $$
Differentiate both sides wrt. s

$$ \frac{ds'}{ds} = \frac{\partial w}{\partial s} + \frac{\partial w}{\partial \pi} \frac{d \pi}{ds} $$

This can be rearranged to form:

$$ \frac{\partial w}{\partial \pi} \frac{d \pi}{ds} = \frac{ds'}{ds} - \frac{\partial w}{\partial s}$$

Reintegrating both sides at the current state gives:

$$ \frac{\partial w}{\partial \pi} \pi(s) = \int \frac{ds'}{ds} - \frac{\partial w}{\partial s} ds$$

Now in this equation we know the LHS $\frac{\partial w}{\partial \pi}$ but not the policy as this is something we are trying to derive. In the RHS we know $\frac{\partial w}{\partial s}$ but not $\frac{ds'}{ds}$. Hence, there are two unknowns but the equation suggests we can solve for a given state deformation using least squares as this formulation is least squares normal form. The RHS suggests its some path integral over our ideal path which is something we need to find or calculate. 

## Determining the ideal path

For a long time I've had a feeling that if we have a good dynamics model then any policy we want should be extractable from such a model. For this theory I have leveraged concepts in differential geometry and control theory to invoke a manifold for which planning can be done upon.

Algorithms such as Q-Learning and SARSA require value functions to help quantify whether a state is ideal or should be traveled towards. This value function is typically learned through trial and error, exploration and exploitation but relies entirely on the reward structure of the environment. This means human engineering of a reward function is required and if such a reward function is too poor to represent the environment, the agent will learn a poor value function and perform poorly as a result. This reward based learning is really good for situations where the goal is not known but for the majority of situations where reinforcement learning is employed, the goal state is known and I wish to leverage this. 

Consider the jacobian $\frac{\partial w}{\partial a}$ which is the derivative of the world model with respect to the action inputs. This is a matrix representing how actions at the current state influence the next state. Note that this jacobian will be computed at neutral actions for reference. Hence, the jacobian represents if I dont do nothing at this current state, how will I deform the state space. 

We can invoke a concept from control theory called the Controllability Grammian $\frac{\partial w}{\partial a} \frac{\partial w}{\partial a}^T$ which is a semi-positive definite matrix defined at every state in state space. We can then interpret this metric as a sometimes degenerate Riemannian metric. Hence, we now have an invoked Riemmanian manifold over the state space which morphs distances according to how reachable any state is from any other. 

The planning problem has now turned into a geodesic solving problem whereby any geodesic between the current state and the goal state is a potential planned path. Hence, for any path we find, the tangent direction along that geodesic path at the starting point is the ideal state deformation that can be plugged into the normal equation derived above to recover an action to be performed. 

## Parameterising the curve

The question now becomes how do we find such geodesics over the manifold. There are many potential approaches to this, my initial experiemnts used an iterative discrete path relaxation method which is somewhat inefficient. Another method I am investigating currently is using a neural network to parameterise the curve. I will talk about this below:

Any geodesic finding method involved minimising the energy functional equation

$$ \int_{t_0}^{t_1} v^T M v \space dt $$

where $v$ is the velocity of the curve at time $t$ and M is the metric at time $t$. For my case I am trying to optimise $v$ such that conditioned on the goal state, all paths have minimal energy. The equation in my case looks a bit like this:

$$ \int_{t_0}^{t_1} v^T J J^T v \space dt = \int_{t_0}^{t_1} ||J^T v||_2^2 \space dt$$

This is now just the squared euclidean norm of a jacobian vector product which is much easier to compute than the full jacobian and deriving the metric. 

## The loss function for the neural network

Using this energy functional representation I derive a neural network loss function which respects both the energy and distance to goal. 

$$ L = \int_{t_0}^{t_1} ||J^T \delta_s||_2^2 \space dt + \lambda ||s_t - s_g||^2$$

This loss function is interesting because for any discrete path the integral turns into a summation and the derivative is easy enough to compute but the second term which penalises based on euclidean distance to goal acts as a constraint. Moreover, the lambda hyperparameter acts as a term to encourage or discourage extra planning and I believe can be engineered to dynamically choose how many steps ahead to plan before executing action sequences.

$$ L = \sum_{t_0}^{t_T} ||J^T \delta_s||_2^2 \space dt + \lambda ||s_t - s_g||^2$$

This formulation allows for the path energy to be easily calculated via a vector jacobian product which has significant performance benefits for the algorithm itself.

$$ ||J^T \delta_s||_2^2 = ||(\delta_s^T J)^T||_2^2 = \delta_s^T JJ^T \delta_s $$

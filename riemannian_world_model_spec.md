# Riemannian Geometry from Neural World Models: Formal Specification

## 1. Problem Setup

### State and Action Spaces
- State space: $\mathcal{S} \subseteq \mathbb{R}^n$
- Action space: $\mathcal{A} \subseteq \mathbb{R}^m$
- We assume both spaces are continuous and the environment is deterministic

### World Model
The world model is a multi-layer perceptron (MLP):

$$f_\theta: \mathcal{S} \times \mathcal{A} \rightarrow \mathcal{S}$$

mapping current state and action to predicted next state:

$$\hat{s}_{t+1} = f_\theta(s_t, a_t)$$

**Architecture:** Standard MLP with concatenated input $[s, a] \in \mathbb{R}^{n+m}$, hidden layers with fully differentiable activations, and linear output layer of dimension $n$.

**Training objective:** Mean squared error on observed transitions $(s_t, a_t, s_{t+1})$:

$$\mathcal{L}(\theta) = \mathbb{E}\left[\|f_\theta(s_t, a_t) - s_{t+1}\|^2\right]$$

---

## 2. Jacobian Pushforward Metric

### Action Jacobian
For a fixed state $s \in \mathcal{S}$ and action $a \in \mathcal{A}$, the Jacobian of the world model with respect to the action is:

$$J(s, a) = \frac{\partial f_\theta(s, a)}{\partial a} \in \mathbb{R}^{n \times m}$$

Entry $(i, j)$ gives the sensitivity of output dimension $i$ to action dimension $j$:

$$J_{ij}(s, a) = \frac{\partial f_{\theta,i}(s, a)}{\partial a_j}$$

**Computation:** $J$ is computed via reverse-mode automatic differentiation (backpropagation), reusing intermediate activations cached during the forward pass. Computing the full Jacobian requires $n$ backward passes — one per output dimension — each initiated with a one-hot vector $e_i$ as the vector-Jacobian seed.

In PyTorch:
```python
J = torch.autograd.functional.jacobian(
    lambda a: world_model(s, a), a
)  # shape: (n, m)
```

### Metric Tensor
The pushforward metric tensor at $(s, a)$ is:

$$g(s, a) = J(s, a) J(s, a)^T \in \mathbb{R}^{n \times n}$$

**Properties:**
- Symmetric by construction: $g = g^T$
- Positive semi-definite: $v^T g v \geq 0$ for all $v \in \mathbb{R}^n$
- Positive definite (full rank) when $J$ has rank $n$, i.e. when $m \geq n$ and the world model is sufficiently expressive
- State-dependent: $g$ varies across $\mathcal{S}$ because the Jacobian depends on the cached forward pass activations, which change with $s$

**Degeneracy:** If $\text{rank}(J) < n$, then $g$ is only positive semi-definite. This occurs when the action space has fewer dimensions than the state space ($m < n$) or when the world model has learned that some state dimensions are insensitive to all actions. In practice a small regularization term $\epsilon I$ can be added: $g_\epsilon = JJ^T + \epsilon I$.

**Interpretation:** $g(s, a)$ defines a local inner product on the tangent space of $\mathcal{S}$ at $s$. The length of a tangent vector $v$ under this metric is:

$$\|v\|_g = \sqrt{v^T g(s, a) v}$$

Directions in state space where the world model is highly sensitive to actions have large metric values — they are geometrically "close" in the sense that small actions cause large state changes. Insensitive directions have small metric values.

---

## 3. Geodesic Computation

### Geodesic Energy Functional
A smooth curve $\gamma: [0, 1] \rightarrow \mathcal{S}$ connecting $s_\text{start} = \gamma(0)$ to $s_\text{goal} = \gamma(1)$ has Riemannian energy:

$$E[\gamma] = \int_0^1 \dot{\gamma}(t)^T g(\gamma(t)) \dot{\gamma}(t) \, dt$$

where $\dot{\gamma}(t)$ is the tangent vector at $\gamma(t)$. A geodesic is a curve that minimizes this energy subject to the boundary conditions.

**Note on action dependence:** The metric $g(s, a)$ depends on both state and action. For geodesic computation we evaluate the metric at a fixed reference action — specifically the zero action $a = 0$ — giving a state-dependent metric $g(s) := g(s, 0)$. This captures the geometry of the state space under the world model's learned dynamics without conflating the metric with a specific action choice.

### Discrete Waypoint Formulation
We represent the geodesic as a sequence of $N$ waypoints:

$$\{s_0, s_1, \ldots, s_{N-1}, s_N\}$$

where $s_0 = s_\text{start}$ and $s_N = s_\text{goal}$ are fixed boundary conditions, and $s_1, \ldots, s_{N-1}$ are free optimization variables.

The continuous energy functional is approximated by the discrete energy:

$$E_\text{discrete} = \sum_{i=0}^{N-1} \delta_i^T \, g(s_i) \, \delta_i$$

where $\delta_i = s_{i+1} - s_i$ is the displacement vector between consecutive waypoints.

The metric $g(s_i)$ is evaluated at each waypoint $s_i$ using the world model's Jacobian.

### Optimization Problem
$$\min_{s_1, \ldots, s_{N-1}} \sum_{i=0}^{N-1} (s_{i+1} - s_i)^T \, g(s_i) \, (s_{i+1} - s_i)$$

subject to: $s_0 = s_\text{start}$, $s_N = s_\text{goal}$ fixed.

**Optimization procedure:**
- Initialize waypoints by linear interpolation between $s_\text{start}$ and $s_\text{goal}$
- Treat intermediate waypoints $\{s_1, \ldots, s_{N-1}\}$ as PyTorch parameters
- Minimize $E_\text{discrete}$ via gradient descent (Adam optimizer)
- Gradient flows through both the displacement vectors and the metric evaluation at each waypoint

In PyTorch:
```python
# Initialize waypoints by linear interpolation
t = torch.linspace(0, 1, N+1)
waypoints = (1 - t[:, None]) * s_start + t[:, None] * s_goal
waypoints = waypoints[1:-1].clone().requires_grad_(True)

optimizer = torch.optim.Adam([waypoints], lr=1e-3)

for step in range(n_steps):
    optimizer.zero_grad()
    pts = torch.cat([s_start[None], waypoints, s_goal[None]], dim=0)
    
    energy = 0
    for i in range(N):
        delta = pts[i+1] - pts[i]
        J = jacobian(world_model, pts[i], a_ref)  # shape: (n, m)
        g = J @ J.T  # shape: (n, n)
        g_reg = g + eps * torch.eye(n)
        energy = energy + delta @ g_reg @ delta
    
    energy.backward()
    optimizer.step()
```

---

## 4. Empirical Tests

### Environment
A 2D continuous navigation task with symmetric dynamics. State $s = (x, y) \in \mathbb{R}^2$, action $a = (\Delta x, \Delta y) \in \mathbb{R}^2$.

The ground truth dynamics are:

$$s_{t+1} = s_t + a_t + \eta(s_t)$$

where $\eta(s_t)$ is a state-dependent nonlinear perturbation that makes the world model nontrivial to learn, while keeping the environment symmetric. Concretely:

$$\eta(s) = \alpha \cdot \sin(s)$$

for some small $\alpha$, applied elementwise. This introduces curvature into the learned metric without asymmetry.

### Test 1: Metric Sanity Check
**Goal:** Verify the learned metric $g(s)$ varies sensibly across state space.

**Procedure:**
- Train world model on random transitions in the environment
- Evaluate $g(s)$ on a grid of states
- Visualize as metric ellipses: at each grid point, plot the ellipse $\{v : v^T g(s) v = 1\}$
- Ellipse shape and orientation should reflect the local sensitivity of the dynamics

**Success criterion:** Ellipses vary smoothly and systematically across state space in a way that reflects the known structure of $\eta(s)$.

### Test 2: Geodesic vs Straight Line
**Goal:** Verify that learned geodesics deviate meaningfully from straight lines in Euclidean space.

**Procedure:**
- Select pairs of start and goal states in regions of high metric curvature
- Compute discrete geodesic using waypoint optimization
- Compare geodesic path length under the learned metric vs straight line path length under the same metric
- Geodesic should have strictly lower energy than the straight line

**Success criterion:** Geodesic energy $<$ straight line energy for all test pairs, with the deviation largest in high-curvature regions.

### Test 3: Metric Consistency
**Goal:** Verify the metric is geometrically consistent — nearby states have similar metrics.

**Procedure:**
- Evaluate $g(s)$ and $g(s + \epsilon v)$ for small perturbations $\epsilon v$
- Measure $\|g(s + \epsilon v) - g(s)\|_F / \epsilon$ as a function of $\epsilon$
- Should converge to a finite limit (the derivative of the metric) as $\epsilon \to 0$

**Success criterion:** Smooth variation of the metric across state space with no discontinuities.

### Test 4: Planning with Geodesic Distance
**Goal:** Verify that geodesic distance is a more informative planning signal than Euclidean distance.

**Procedure:**
- Define a goal-reaching task in a region of high metric curvature
- Compare two planners: one using Euclidean distance to goal, one using geodesic distance
- Measure steps to goal and path efficiency

**Success criterion:** Geodesic-guided planner reaches goal more efficiently in high-curvature regions.

---

## 5. Implementation Notes

### Computational Cost
- Each metric evaluation requires one forward pass and $n$ backward passes through the world model
- For 2D state space ($n=2$) this is cheap — 2 backward passes per waypoint per optimization step
- Cost scales with $n$, which motivates low-dimensional test environments initially

### Regularization
- Always add $\epsilon I$ to $g$ before inversion or use in metric computations to handle near-degeneracy
- Typical value: $\epsilon = 10^{-4}$

### Hyperparameters to tune
- Number of waypoints $N$ — start with $N = 20$
- Optimization steps — start with 1000
- Learning rate — start with $10^{-3}$
- Regularization $\epsilon$ — start with $10^{-4}$

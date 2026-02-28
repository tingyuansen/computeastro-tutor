# Probability Distributions and Cluster Detection
 
- By Yuan-Sen Ting, January 2025, for ASTRON 5550
 
In this tutorial, we will explore concepts in probability theory through the practical lens of stellar cluster detection. While stars in our Galaxy generally follow a smooth distribution, stellar clusters manifest as local overdensities - regions where the stellar density exceeds the background. This presents an ideal setting to explore how probability theory allows us to quantify and detect such deviations from random expectations.
 
In a uniform stellar field without clusters, the distribution of stars follows well-understood statistical patterns. When a stellar cluster is present, we observe deviations from these expected patterns. By quantifying how unlikely these deviations are under normal circumstances, we can identify potential clusters with statistical confidence.
 
This tutorial is inspired by a recent search for intermediate-mass black holes (IMBHs) in the Milky Way halo ([Greene et al. 2021](https://arxiv.org/abs/2105.04581)). The key insight is that IMBHs should retain bound stellar clusters, creating detectable overdensities. By analyzing the statistical significance of stellar counts relative to the background expectation, we can identify candidate clusters or establish meaningful upper limits on the IMBH population when no significant overdensities are found. The same statistical framework can be applied to other astronomical phenomena, such as detecting galaxy clusters in large-scale structure surveys, or identifying excess high-energy particle events that could originate from exotic sources like dark matter annihilation.
 
## Prerequisites
 
### What You Should Already Know
 
Before starting this lab, you should be familiar with:
1. **Basic Python**: Comfort with Python syntax and NumPy arrays
2. **Probability Theory**: Understanding of basic probability concepts and distributions
 
### What You'll Learn
 
After completing this lab, you'll be able to:
1. **Apply Probability Theory**: Develop probabilistic models for astronomical point processes
2. **Work with Distributions**: Gain practical experience with Poisson and related distributions, as well as finding the best characteristic of the distribution through maximum likelihood estimation.
3. **Implement Statistical Tests**: Construct tests for cluster detection
4. **Handle Spatial Statistics**: Analyze spatial point patterns using probability theory
5. **Master Core Concepts**: Apply joint, conditional, marginal distributions as well as mutual information to real data

Let's begin by setting up our computational environment:



```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy import stats
import seaborn as sns

# Set style for better looking plots
plt.rcParams['figure.figsize'] = [10, 10]
plt.rcParams['font.size'] = 20
plt.rcParams['axes.labelsize'] = 20
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['legend.fontsize'] = 20

# set a random seed for reproducibility
np.random.seed(42)

%matplotlib inline
```

## Modeling the Stellar Background Field
  
In developing our statistical framework for cluster detection, we begin with the simplest case: a uniform random distribution of points in a two-dimensional field. This idealization serves as our null hypothesis - the expected distribution in the absence of clusters. We model this as a spatial Poisson process, following the same probability distribution described in the introduction.
  
This simple mock data several key assumptions:
1. Spatial homogeneity: The background density $\rho$ is constant across the field
2. Spatial stationarity: The statistical properties are invariant under translation
3. Complete spatial randomness: The presence of a star at one location does not affect the probability of finding stars at other locations
  
While this idealized model provides a useful starting point for developing our statistical methodology, it's important to acknowledge its limitations in real astronomical applications. In practice, the stellar density field $\rho(l,b)$ varies significantly with Galactic coordinates due to:
- The exponential structure of the Galactic disk
- The presence of spiral arms and other large-scale structures
- Differential extinction across the field
- Incompleteness effects in the source detection

For our current investigation, we will work with the homogeneous model while remaining mindful of these complexities. This allows us to focus on the statistical principles while recognizing where additional sophistication would be needed for real applications.
  
Let's implement this model in Python:


```python
def generate_random_field(n_points, field_size=(1000, 1000)):
    """
    Generate n_points randomly distributed in a 2D field
    
    Parameters:
    -----------
    n_points : int
        Number of points to generate
    field_size : tuple
        Size of field in (x, y)
        
    Returns:
    --------
    points : array
        Array of shape (n_points, 2) containing point coordinates
    """
    x = np.random.uniform(0, field_size[0], n_points)
    y = np.random.uniform(0, field_size[1], n_points)
    return np.column_stack((x, y))

# Generate 10000 random points
points = generate_random_field(10000)

# Plot the points
plt.figure(figsize=(10, 10))
plt.scatter(points[:,0], points[:,1], s=1, alpha=0.5)
plt.title('Random Point Distribution')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()
```


    
![png](Tutorial_2_output_3_0.png)
    


## Random Variables and Counting Statistics
 
In astronomical observations, we often encounter situations that highlight the fundamental distinction between deterministic and random variables discussed in the lecture. Consider our simulated field of stars:
 
The average stellar density in any region - determined by physical properties of the Galaxy - is a deterministic variable. However, the actual number of stars $N$ we observe in a given region is a random variable. This distinction mirrors our discussion of orbital periods in the lecture: while a planet's true orbital period is deterministic, our measurements of it contain uncertainty that makes them random variables.
 
For counting observations like our stellar field, the relationship between these variables takes a specific mathematical form. When we count objects (like stars) where:
1. Each count is independent of other counts 
2. The average rate of counts in a region is fixed
3. We can't have two objects at exactly the same position
 
The number of counts follows the Poisson distribution:
 
$P(N = k|\lambda) = \frac{\lambda^k e^{-\lambda}}{k!}$
 
where $\lambda = \rho A$ is the expected number of stars given the background stellar density $\rho$ and area $A$.
 
Let's visualize this by analyzing the distribution of stars in circular regions. We'll create concentric annuli (rings) around random points and count the stars within each:



```python
def plot_field_with_annuli(points, center):
    plt.figure(figsize=(18, 10))
    
    # Define radii for the annuli
    inner_radius = 0
    middle_radius = 20
    outer_radius = 40
    
    # Plot points and annuli
    plt.subplot(1, 2, 1)
    plt.scatter(points[:,0], points[:,1], s=1, alpha=0.5, color='gray')
    
    # First annulus (0-20)
    # Create patches for inner annulus with forward hatching
    wedge1 = matplotlib.patches.Wedge(center, middle_radius, 0, 360, 
                                    width=middle_radius-inner_radius,
                                    fill=False, hatch='///', 
                                    color='red', alpha=0.5)
    plt.gca().add_patch(wedge1)
    
    # Second annulus (20-40)
    # Create patches for outer annulus with backward hatching
    wedge2 = matplotlib.patches.Wedge(center, outer_radius, 0, 360,
                                    width=outer_radius-middle_radius,
                                    fill=False, hatch='\\\\\\',
                                    color='red', alpha=0.5)
    plt.gca().add_patch(wedge2)
    
    # Add circle boundaries
    for radius in [inner_radius, middle_radius, outer_radius]:
        circle = plt.Circle(center, radius, fill=False, color='red')
        plt.gca().add_artist(circle)
    
    plt.scatter(center[0], center[1], color='red', s=50, label='Center')
    plt.axis('equal')
    plt.title('Field with Annuli')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    distances = np.sqrt(np.sum((points - center)**2, axis=1))
    
    # First annulus: 0-20
    mask = (distances >= inner_radius) & (distances < middle_radius)
    points_in_annulus = points[mask]
    plt.scatter(points_in_annulus[:,0], points_in_annulus[:,1],
                label=f'Annulus 1 ({inner_radius}-{middle_radius} pixels)')
    
    # Second annulus: 20-40
    mask = (distances >= middle_radius) & (distances < outer_radius)
    points_in_annulus = points[mask]
    plt.scatter(points_in_annulus[:,0], points_in_annulus[:,1],
                label=f'Annulus 2 ({middle_radius}-{outer_radius} pixels)')
    
    plt.title('Points by Annulus')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.tight_layout()
    plt.show()

# Generate and plot field with annuli
points = generate_random_field(10000)
center = [500, 500]
plot_field_with_annuli(points, center)
```


    
![png](Tutorial_2_output_5_0.png)
    


This visualization helps us understand how the random variable $N$ (number of stars) relates to the deterministic background density in different regions. Let's analyze whether these counts truly follow our expected Poisson distribution.

For our uniform random field, the expected number of stars $\lambda$ in an annulus should be proportional to its area. Given an inner radius $r_1$ and outer radius $r_2$, the area is:

$A = \pi(r_2^2 - r_1^2)$

With our uniform background density $\rho$ (points per unit area), we expect:

$\lambda = \rho A = \rho\pi(r_2^2 - r_1^2)$

We can estimate $\rho$ from our simulation since we know we generated 10000 points in a 1000 × 1000 field, giving $\rho = 0.01$ points per unit area. To compare our observations with the Poisson distribution, we'll use `scipy.stats.poisson.pmf(k, λ)` calculates the probability mass function of the Poisson distribution, $P(X=k|\lambda) = \frac{\lambda^k e^{-\lambda}}{k!}$, for each possible count $k$.



```python
def analyze_annulus_counts(counts, r_inner, r_outer, rho=0.01):
    """
    Analyze counts in an annulus and compare to expected Poisson distribution
    """
    # Calculate expected lambda from geometry
    area = np.pi * (r_outer**2 - r_inner**2)
    lambda_expected = rho * area
    lambda_observed = np.mean(counts)
    
    plt.figure(figsize=(10, 6))
    
    # Create integer bins that fully span our data
    bin_edges = np.arange(min(counts)-0.5, max(counts)+1.5, 1)
    
    # Plot histogram with these exact bins
    plt.hist(counts, bins=bin_edges, density=True, alpha=0.5,
            label='Observed counts', color='lightblue')
    
    # Create x values for Poisson PMF at exact integers
    x = np.arange(min(counts), max(counts)+1)
    poisson = stats.poisson.pmf(x, lambda_observed)
    
    # Plot Poisson PMF at these exact values
    plt.plot(x, poisson, 'r-', linewidth=2, 
            label=f'Poisson(λ={lambda_observed:.1f})')
    
    plt.title(f'Counts in Annulus {r_inner:.1f}-{r_outer:.1f}')
    plt.xlabel('Number of Points')
    plt.ylabel('Probability')
    plt.legend()
    
    # Set x-axis to show fewer ticks
    plt.xticks(np.arange(min(counts), max(counts)+1, 5))  # Show every 5th tick
    
    plt.show()
    
    print(f"Expected λ from area: {lambda_expected:.2f}")
    print(f"Observed mean count: {lambda_observed:.2f}")
    print(f"Observed variance: {np.var(counts):.2f}")

# Define radii
radii = np.array([0, 20, 40]) 

# Calculate counts for each point as center
all_counts = []

# Calculate all pairwise distances with periodic boundary conditions
field_size = 1000  # Size of the field
distances = np.zeros((len(points), len(points)))
for i in range(len(points)):
    dx = points[:, 0] - points[i, 0]
    dy = points[:, 1] - points[i, 1]
    
    # Apply periodic boundary conditions
    dx = np.where(dx > field_size/2, dx - field_size, dx)
    dx = np.where(dx < -field_size/2, dx + field_size, dx)
    dy = np.where(dy > field_size/2, dy - field_size, dy)
    dy = np.where(dy < -field_size/2, dy + field_size, dy)
    
    distances[i] = np.sqrt(dx**2 + dy**2)

for i in range(len(points)):
    counts = np.zeros(len(radii)-1)  # Store counts for each annulus
    
    for j in range(len(radii)-1):
        r_inner = radii[j]
        r_outer = radii[j+1]
        mask = (distances[i] >= r_inner) & (distances[i] < r_outer)
        counts[j] = np.sum(mask)
    
    all_counts.append(counts)

# Convert to numpy array for easier analysis
all_counts = np.array(all_counts)

# Analyze counts in all three annuli
for i in range(2):
    analyze_annulus_counts(all_counts[:,i], radii[i], radii[i+1])
```


    
![png](Tutorial_2_output_7_0.png)
    


    Expected λ from area: 12.57
    Observed mean count: 13.54
    Observed variance: 12.56



    
![png](Tutorial_2_output_7_2.png)
    


    Expected λ from area: 37.70
    Observed mean count: 37.78
    Observed variance: 37.03


Note that we use every point as a potential center, giving us much better sampling statistics. This is important because with more samples, we can better determine if the observed distribution truly matches our theoretical expectation. Additionally, using each point as a center gives us a natural way to identify if a star belongs to an outlying group or cluster - points in clusters will show excess counts in their surrounding annuli compared to the Poisson expectation.
  
Also above, we employ periodic boundary conditions to avoid edge effects, treating our field as a continuous torus. This is crucial because without periodic boundaries, points near the edges of our field would have fewer neighbors than points in the center, simply due to the artificial boundary we imposed. By wrapping the field into a torus (imagine connecting the left edge to the right edge, and the top edge to the bottom edge), we ensure that every point has a complete set of neighbors within our chosen radius, making the density truly uniform everywhere. Note that this periodic condition is only used here for convenience in our calculation - in practice with real data, we would instead leave a buffer region around the edges of our field and only analyze points sufficiently far from the boundaries.
  
As shown in the plots above, the number counts at different radii follow nicely the expected Poisson distribution as expected.

## Joint and Conditional Distributions in Point Counts

The distributions we plotted earlier for each annulus show $P(N_i)$, where $N_i$ represents the number of points in the $i$-th annulus ($i = 1,2$ for our two annuli defined by radii $[0-20]$, $[20-40]$), where the radii here are in pixel unit. These are marginal distributions in the sense that they represent the probability of observing $N_i$ points in annulus $i$ regardless of the counts in other annuli:

$P(N_i) = \sum_j P(N_i,N_j)$

where $P(N_i,N_j)$ is the joint probability of observing $N_i$ points in annulus $i$ and $N_j$ points in annulus $j$.

Let's examine the joint distribution $P(N_1,N_2)$ between the first two annuli. We can estimate this numerically by creating a 2D histogram of our counts:



```python
def plot_joint_distribution(all_counts):
    """
    Plot joint distribution between first two annuli
    """
    plt.figure(figsize=(10, 8))
    
    # Create 2D histogram
    h = plt.hist2d(all_counts[:,0], all_counts[:,1], bins=20, density=True, cmap='Blues')
    plt.colorbar(h[3], label='$P(N_1,N_2)$')
    
    plt.xlabel('$N_1$ (counts in 0-20 annulus)')
    plt.ylabel('$N_2$ (counts in 20-40 annulus)')
    plt.title('Joint Distribution $P(N_1,N_2)$')
    plt.show()

plot_joint_distribution(all_counts)

```


    
![png](Tutorial_2_output_10_0.png)
    


We can examine the conditional distribution $P(N_2|N_1)$, which represents the probability of finding $N_2$ points in the second annulus given that we observed $N_1$ points in the first annulus. Since we are dealing with discrete Poisson counts, we can select points with exact values of $N_1$ (e.g., $N_1=13$ and $N_1=15$) and examine the corresponding distributions of $N_2$ values: 



```python
def plot_conditional_distribution(all_counts):
    """
    Plot conditional distribution of N₂ for different N₁ values
    """
    # Choose two specific N₁ values to examine
    N1_values = [13, 15]  # Two specific N₁ values to condition on
    
    plt.figure(figsize=(10, 6))
    colors = ['blue', 'red']
    
    for N1, color in zip(N1_values, colors):
        # Select points where N₁ exactly matches our chosen value
        matches = all_counts[all_counts[:,0] == N1]
        plt.hist(matches[:,1], bins=10, density=True, alpha=0.5,
                label=f'$N_1 = {N1}$', color=color)
    
    plt.xlabel('$N_2$ (counts in 20-40 annulus)')
    plt.ylabel('$P(N_2|N_1)$')
    plt.title('Conditional Distribution $P(N_2|N_1)$')
    plt.legend()
    plt.show()

plot_conditional_distribution(all_counts)
```


    
![png](Tutorial_2_output_12_0.png)
    


Looking at the conditional distributions $P(N_2|N_1)$ for $N_1=13$ and $N_1=15$, we can see they are very similar. This is expected because in a truly random point process, the number of points falling in one annulus should not influence the number falling in another non-overlapping annulus - the points are placed independently of each other.
 
Mathematically, independence is defined by the conditional probability being equal to the marginal probability:
 
$P(N_2|N_1) = P(N_2)$
 
From the product rule of probability, we know that:
 
$P(N_1,N_2) = P(N_2|N_1)P(N_1)$
 
Substituting the independence condition:
 
$P(N_1,N_2) = P(N_2)P(N_1)$
  
This shows that when two variables are independent, their joint probability factorizes into a product of marginal probabilities. In other words, knowing the value of one variable tells us nothing about the other variable. This factorization is advantageous because it greatly simplifies probability calculations - instead of having to work with the full joint distribution $P(N_1,N_2)$, we can work with the simpler marginal distributions $P(N_1)$ and $P(N_2)$ separately. This is particularly useful when dealing with high-dimensional data or when we need to estimate probabilities from limited samples.
  



## Mutual Information
 
We can quantify the degree of independence between $N_1$ and $N_2$ by calculating their mutual information $I(N_1;N_2)$. The mutual information measures how much knowing one variable reduces our uncertainty about the other variable. It is defined as:
 
$I(N_1;N_2) = \sum\sum P(N_1,N_2) \log_2\left[\frac{P(N_1,N_2)}{P(N_1)P(N_2)}\right]$
 
This definition has several intuitive properties:
 
1. When $N_1$ and $N_2$ are independent, $P(N_1,N_2) = P(N_1)P(N_2)$, so their ratio is 1, and $\log_2(1) = 0$. This is why mutual information is exactly zero for independent variables.
 
2. We can mathematically prove (through what is called Jensen's inequality) that mutual information is always non-negative, except when the variables are independent (in which case it equals zero). This makes mutual information an excellent measure of how dependent two variables are on each other.
  
3. Historically, we use $\log_2$ because information is traditionally measured in bits - each bit represents a binary choice that reduces uncertainty by half. For example, a mutual information of 1 bit means knowing one variable reduces our uncertainty about the other variable by one binary question.
 
Therefore, mutual information provides a natural measure of statistical dependence: zero indicates complete independence, while positive values indicate the variables share information, with larger values meaning stronger statistical dependence. And less than 0.1 bit is usually considered weak-to-negligible correlation.


```python
def calculate_mutual_information(counts, annulus1=0, annulus2=1):
    """
    Calculate the mutual information I(N₁;N₂) between counts in two annuli.
    
    The mutual information is defined as:
    I(N₁;N₂) = Σ P(N₁,N₂) log₂[P(N₁,N₂)/(P(N₁)P(N₂))]
    
    Parameters:
    -----------
    counts : ndarray
        Array of counts with shape (n_samples, n_annuli)
    annulus1, annulus2 : int
        Indices of the annuli to compare
        
    Returns:
    --------
    float
        Mutual information in bits
    """
    # Get unique values and their counts for each annulus
    n1_vals, n1_counts = np.unique(counts[:,annulus1], return_counts=True)
    n2_vals, n2_counts = np.unique(counts[:,annulus2], return_counts=True)
    
    # Calculate marginal probabilities
    p_n1 = n1_counts / len(counts)
    p_n2 = n2_counts / len(counts)
    
    # Calculate joint probabilities
    p_joint = {}
    for i in range(len(counts)):
        key = (counts[i,annulus1], counts[i,annulus2])
        p_joint[key] = p_joint.get(key, 0) + 1
    
    # Normalize joint probabilities
    for key in p_joint:
        p_joint[key] /= len(counts)
    
    # Calculate mutual information
    mutual_info = 0
    for (n1, n2), p_n1n2 in p_joint.items():
        # Find corresponding marginal probabilities
        i = np.where(n1_vals == n1)[0][0]
        j = np.where(n2_vals == n2)[0][0]
        mutual_info += p_n1n2 * np.log2(p_n1n2 / (p_n1[i] * p_n2[j]))
    
    return mutual_info

# Calculate mutual information between first two annuli
mi = calculate_mutual_information(all_counts)
print(f"Mutual information: {mi:.3f} bits")

```

    Mutual information: 0.062 bits


## Detecting Clusters Through Likelihood Analysis

Having established that our background field follows Poisson statistics, we can now use this understanding to detect clusters. The key idea is that stellar clusters will appear as regions where the number of neighboring stars $N$ around individual stars deviates significantly from our Poisson expectation. Here, $N$ represents the count of stars within a specified radius around each individual star.

Let's first inject artificial clusters into our field. For simplicity, we'll model each cluster as a 2D Gaussian distribution of points:

Let 

$(x_c, y_c) \sim \mathcal{U}([0,L]^2)$ 

be the cluster center drawn uniformly from the field of size $L$, where $L=1000$ pixels is the size of our field. Then each star in the cluster follows:

$(x,y) \sim \mathcal{N}((x_c,y_c), \sigma^2I_2)$
 
where $\sigma^2$ controls the cluster size. We choose cluster sizes roughly comparable to our analysis annuli ($\sigma \sim 20$ pixels) to ensure optimal detection sensitivity.



```python
def generate_cluster(n_points, center, sigma):
   """
   Generate a cluster of points with 2D Gaussian distribution
   
   Parameters:
   -----------
   n_points : int
       Number of points in cluster
   center : array-like
       (x,y) coordinates of cluster center 
   sigma : float
       Standard deviation of Gaussian distribution
       
   Returns:
   --------
   points : array
       Array of shape (n_points, 2) containing cluster point coordinates
   """
   # Generate points from 2D Gaussian
   x = np.random.normal(center[0], sigma, n_points)
   y = np.random.normal(center[1], sigma, n_points)
   
   return np.column_stack((x, y))

# Set random seed for reproducibility  
np.random.seed(42)

# Field parameters
L = 1000  # Field size in pixels

# Generate background points
background_points = generate_random_field(10000)

# Generate clusters
# First cluster: 50 points, sigma=20
center1 = np.random.uniform(0, L, 2)  # Random center
cluster1 = generate_cluster(200, center1, 20)

# Second cluster: 100 points, sigma=15 
center2 = np.random.uniform(0, L, 2)  # Random center
cluster2 = generate_cluster(100, center2, 15)

# Combine background and clusters
field_with_clusters = np.vstack((background_points, cluster1, cluster2))

# Plot the field
plt.figure(figsize=(16, 7))

# Plot full field
plt.subplot(1, 2, 1)
plt.scatter(field_with_clusters[:,0], field_with_clusters[:,1], 
           s=1, alpha=0.5)
plt.title('Field with Injected Clusters')
plt.xlabel('X [pixels]')
plt.ylabel('Y [pixels]')

# Plot zoomed view of first cluster
plt.subplot(1, 2, 2)
margin = 100
plt.scatter(field_with_clusters[:,0], field_with_clusters[:,1], 
           s=20, alpha=0.5)
plt.xlim(center1[0]-margin, center1[0]+margin)
plt.ylim(center1[1]-margin, center1[1]+margin)
plt.title('Zoomed View of First Cluster')
plt.xlabel('X [pixels]')
plt.ylabel('Y [pixels]')

# Add cluster centers
plt.subplot(1, 2, 1)
plt.scatter([center1[0], center2[0]], [center1[1], center2[1]], 
           color='red', marker='x', s=50, label='Cluster Centers')
plt.legend()

plt.tight_layout()
plt.show()

# Print cluster parameters
print(f"First cluster: {len(cluster1)} points at ({center1[0]:.1f}, {center1[1]:.1f})")
print(f"Second cluster: {len(cluster2)} points at ({center2[0]:.1f}, {center2[1]:.1f})")
```


    
![png](Tutorial_2_output_17_0.png)
    


    First cluster: 200 points at (730.0, 184.5)
    Second cluster: 100 points at (179.0, 657.2)


## Likelihood Analysis
   
For each point in our field, we can calculate $N$, the number of neighbors within a given radius. Under our null hypothesis (no cluster present), this count should follow the Poisson distribution we characterized earlier:
   
$$P(N|\lambda) = \frac{\lambda^N e^{-\lambda}}{N!}$$
   
This probability $P(N|\lambda)$ represents the likelihood - that is, given our background model with mean density $\lambda$, it tells us how likely we are to observe exactly $N$ neighbors. The likelihood quantifies the probability of our observed data (the neighbor counts) under our assumed model (random background). A low likelihood means our observations are improbable under the model assumptions.
 
The log-likelihood of observing count $N$ is therefore:
    
$$\log L = N\log(\lambda) - \lambda - \log(N!)$$
    
Taking the logarithm is advantageous in this case as it prevents underflow when dealing with very small probabilities. It also converts the product of probabilities into a sum of log probabilities, which is computationally more stable.
  
Points within clusters will have abnormally high neighbor counts $N$, resulting in low likelihoods under our background model - this makes intuitive sense because finding many neighbors is very improbable if stars were truly randomly distributed. By calculating this likelihood for a grid of positions across our field, we can create a likelihood map that reveals cluster locations as regions of low likelihood (high negative log-likelihood).
  
Let's first examine how the neighbor count distribution $P(N|\lambda)$ differs between background stars and our two clusters. We expect the background to follow a Poisson distribution with the mean density $\lambda$, while points in clusters should show systematically higher neighbor counts due to their enhanced local density. This comparison will help visualize how the likelihood analysis can distinguish between clustered and random distributions by identifying regions where the observed counts are highly improbable under our background-only hypothesis.

For simplicity, we will use $N=N_1$ before with a radius of 20 pixels for our analysis, which roughly matches the size of our injected clusters.



```python
# Calculate all pairwise distances with periodic boundary conditions for new field
field_size = 1000  # Size of the field
distances = np.zeros((len(field_with_clusters), len(field_with_clusters)))
for i in range(len(field_with_clusters)):
    dx = field_with_clusters[:, 0] - field_with_clusters[i, 0]
    dy = field_with_clusters[:, 1] - field_with_clusters[i, 1]
    
    # Apply periodic boundary conditions
    dx = np.where(dx > field_size/2, dx - field_size, dx)
    dx = np.where(dx < -field_size/2, dx + field_size, dx)
    dy = np.where(dy > field_size/2, dy - field_size, dy)
    dy = np.where(dy < -field_size/2, dy + field_size, dy)
    
    distances[i] = np.sqrt(dx**2 + dy**2)

# Define radii for N₁
radii = np.array([0, 20, 40])

# Calculate counts for each point as center
all_counts = []

for i in range(len(field_with_clusters)):
    counts = np.zeros(len(radii)-1)  # Store counts for each annulus
    
    for j in range(len(radii)-1):
        r_inner = radii[j]
        r_outer = radii[j+1]
        mask = (distances[i] >= r_inner) & (distances[i] < r_outer)
        counts[j] = np.sum(mask)
    
    all_counts.append(counts)

all_counts = np.array(all_counts)

# Separate N₁ counts for background and clusters
background_N1 = all_counts[:10000, 0]  # First 10000 points are background
cluster1_N1 = all_counts[10000:10200, 0]  # Next 200 points are cluster 1
cluster2_N1 = all_counts[10200:, 0]  # Last 200 points are cluster 2

# Plot distribution comparison
plt.figure(figsize=(16, 7))

# Plot 1: Histogram comparison with KDE for background
plt.subplot(1, 2, 1)
plt.hist(background_N1, bins=30, density=True, alpha=0.3,
         label='Background', color='gray')
plt.hist(cluster1_N1, bins=30, density=True, alpha=0.5,
         label='Cluster 1', color='blue')
plt.hist(cluster2_N1, bins=30, density=True, alpha=0.5,
         label='Cluster 2', color='red')

# Add theoretical Poisson distribution
x = np.arange(0, max(all_counts[:,0])+1)
lambda_expected = np.mean(background_N1)
poisson = stats.poisson.pmf(x, lambda_expected)
plt.plot(x, poisson, 'k--', label=f'Poisson($\\lambda$={lambda_expected:.1f})')

plt.xlabel('$N_1$ (counts in 0-20 pixel radius)')
plt.ylabel('Density')
plt.title('Distribution of $N_1$')
plt.legend()

# Plot 2: Log-likelihood comparison
plt.subplot(1, 2, 2)
log_likelihoods = stats.poisson.logpmf(all_counts[:,0], lambda_expected)

# Calculate histograms
hist_bg, bins_bg = np.histogram(log_likelihoods[:10000], bins=30)
hist_c1, bins_c1 = np.histogram(log_likelihoods[10000:10200], bins=30)
hist_c2, _ = np.histogram(log_likelihoods[10200:], bins=30)

# Normalize each histogram by its peak value
hist_bg_norm = hist_bg / np.max(hist_bg)
hist_c1_norm = hist_c1 / np.max(hist_c1)
hist_c2_norm = hist_c2 / np.max(hist_c2)

# Plot normalized histograms
bin_centers = (bins_bg[:-1] + bins_bg[1:]) / 2
plt.bar(bin_centers, hist_bg_norm, width=np.diff(bins_bg)[0], alpha=0.3,
        label='Background', color='gray')
plt.bar(bin_centers, hist_c1_norm, width=np.diff(bins_bg)[0], alpha=0.5,
        label='Cluster 1', color='blue')
plt.bar(bin_centers, hist_c2_norm, width=np.diff(bins_bg)[0], alpha=0.5,
        label='Cluster 2', color='red')

# Add KDE for background
kde_bg = stats.gaussian_kde(log_likelihoods[:10000])
x_kde = np.linspace(min(log_likelihoods), max(log_likelihoods), 200)
plt.plot(x_kde, kde_bg(x_kde), 'k-', label='Background KDE')

plt.xlabel('Log-likelihood')
plt.ylabel('Normalized Count')
plt.title('Distribution of Log-likelihoods (Peak Normalized)')
plt.legend()

plt.tight_layout()
plt.show()

# Print summary statistics
print("Mean $N_1$ counts:")
print(f"Background: {np.mean(background_N1):.1f}")
print(f"Cluster 1: {np.mean(cluster1_N1):.1f}")
print(f"Cluster 2: {np.mean(cluster2_N1):.1f}")
print(f"\nExpected from density: {lambda_expected:.1f}")

```


    
![png](Tutorial_2_output_19_0.png)
    


    Mean $N_1$ counts:
    Background: 13.9
    Cluster 1: 56.6
    Cluster 2: 47.2
    
    Expected from density: 13.9


In the right panel, we adopted a technique known as Kernel Density Estimation (KDE) in the right panel. KDE helps us visualize the true shape of a distribution when simple histograms might be misleading. In our case, many log-likelihood values pile up at specific values, making the histogram appear spiky and difficult to interpret. KDE smooths out these spikes by fitting a continuous probability density function, giving us a clearer view of the overall distribution shape.

The comparison aboves reveals several that:
 
1. The background points (gray) closely follow the expected Poisson distribution with $\lambda \approx 14$, validating our random field model
2. Points in clusters (blue and red) show systematically higher $N_1$ counts (typically $40$-$80$ neighbors) compared to background points ($\sim 10$-$20$ neighbors)
3. The log-likelihood distributions show clear separation between background and cluster points, with cluster points having much lower log-likelihoods
 
This clear separation in log-likelihoods suggests we can use it to create a detection map. By calculating the log-likelihood at each position in our field, we can visualize potential clusters as regions of low likelihood:



```python
def calculate_likelihood_map(field, grid_size=50, radius=20, lambda_bg=lambda_expected):
    """
    Calculate log-likelihood map for cluster detection
    """
    # Create grid of positions
    x = np.linspace(0, field_size, grid_size)
    y = np.linspace(0, field_size, grid_size)
    X, Y = np.meshgrid(x, y)
    likelihood = np.zeros((grid_size, grid_size))
    
    # Calculate N₁ and its log-likelihood at each grid point
    for i in range(grid_size):
        for j in range(grid_size):
            # Calculate distances from current position to all points
            dx = field[:, 0] - X[i,j]
            dy = field[:, 1] - Y[i,j]
            
            # Apply periodic boundary conditions
            dx = np.where(dx > field_size/2, dx - field_size, dx)
            dx = np.where(dx < -field_size/2, dx + field_size, dx)
            dy = np.where(dy > field_size/2, dy - field_size, dy)
            dy = np.where(dy < -field_size/2, dy + field_size, dy)
            
            # Count points within radius
            distances = np.sqrt(dx**2 + dy**2)
            N1 = np.sum(distances < radius)
            
            # Calculate log-likelihood
            likelihood[i,j] = stats.poisson.logpmf(N1, lambda_bg)
    
    return X, Y, likelihood

# Calculate likelihood map
X, Y, likelihood = calculate_likelihood_map(field_with_clusters)

# Plot the map
plt.figure(figsize=(10, 8))
plt.pcolormesh(X, Y, likelihood, cmap='viridis')
plt.colorbar(label='Log-likelihood')
plt.scatter([center1[0], center2[0]], [center1[1], center2[1]], 
            color='red', marker='x', s=100, label='True Centers')
plt.xlabel('X [pixels]')
plt.ylabel('Y [pixels]')
plt.title('Cluster Detection Map')
plt.legend()
plt.show()

```


    
![png](Tutorial_2_output_21_0.png)
    


Let's examine two key simplifying assumptions we made in our analysis above:

**1. Known Cluster Size and Strategic Choice of $N_1$**

In our analysis, we assumed prior knowledge of the cluster size and used this to choose $N_1$ strategically. However, in real-world scenarios, cluster sizes are typically unknown. This motivates the use of annuli (rings) for different $N_i$ measurements:

- As we have seen above, using annuli makes the statistics ($N_1$, $N_2$, etc.) statistically independent, enabling separate analysis
- In contrast, using nested circles of increasing radii would introduce correlations, as larger circles encompass all points from smaller ones
- Real applications, such as in Greene et al. 2021, require a more sophisticated approach of searching across multiple cluster sizes with various annuli configurations

**2. Assumed Poisson Distribution for Background**
 
Our choice of a Poisson distribution for modeling background counts is quite advantageous for several reasons:
 
- The Poisson parameter $\lambda$ represents a concrete physical quantity (the average count rate)
- It naturally models discrete count data, which matches our star count observations
- For a pure Poisson process, we can obtain $\lambda$ through a straightforward calculation of the mean from our field data
 
However, this brings us to a crucial consideration: real-world applications typically require us to first properly "fit" the background distribution to understand its underlying characteristics. This fitting process, which helps us determine how well our data actually follows a Poisson distribution and what the true background parameters are, is what we'll investigate in our next section.

### Maximum Likelihood Estimation

Earlier, we defined the likelihood for a single star count observation using the Poisson distribution. The joint likelihood represents the probability of observing $\textbf{ALL}$ our data points simultaneously, assuming they are independent observations.

In our astronomical context, when we observe different regions of the sky (our field), each region gives us a count of stars ($x_i$). The joint likelihood tells us: given a background rate $\lambda$, what is the probability of seeing exactly these counts across all our observed regions? 

For independent observations, the probability of all events occurring together is the product of their individual probabilities:

$\mathcal{L}(\lambda|x_1,...,x_n) = \prod_{i} \frac{\lambda^{x_i} e^{-\lambda}}{x_i!}$

Here, each term $\frac{\lambda^{x_i} e^{-\lambda}}{x_i!}$ represents the probability of observing $x_i$ stars in region $i$, and we multiply these probabilities together because we want $\textbf{ALL}$ these observations to occur.

Taking the log transforms this product into a sum, making computation more tractable and numerically stable:

$\log \mathcal{L}(\lambda|x_1,...,x_n) = \sum_{i} (x_i \log(\lambda) - \lambda - \log(x_i!))$

The higher this joint likelihood value, the better our chosen $\lambda$ explains $\textbf{ALL}$ our observations simultaneously. This is why maximizing this function helps us find the optimal background rate for our entire dataset.
 
By maximizing this log-likelihood with respect to $\lambda$, we can find the optimal background rate that best explains our data. 

We'll proceed with the Poisson assumption for simplicity. Also, even though we could directly estimate $\lambda$ by taking the mean of background counts (which is the analytical MLE solution for Poisson), we'll demonstrate a numerical approach as it generalizes better to more complex scenarios.

We'll use a grid search method to find the $\lambda$ that maximizes our likelihood. Grid search is a straightforward but computationally intensive optimization technique where we:
1. Define a range of possible $\lambda$ values
2. Evaluate the likelihood at each value
3. Select the $\lambda$ that gives the highest likelihood

While grid search is not the most efficient approach (more sophisticated optimization methods like gradient descent or `scipy.optimize` would be faster), it is intuitive and helps us visualize the optimization landscape. We'll discuss more efficient optimization techniques like gradient descent when we cover logistic regression later. Students familiar with optimization libraries like scipy.optimize are encouraged to try implementing a more efficient solution!

Let's implement the grid search to find the $\lambda$ that maximizes our likelihood:


```python
# Function to compute log likelihood for Poisson distribution
def poisson_log_likelihood(lambda_param, counts):
    """
    Compute log likelihood for Poisson distribution
    
    Parameters:
    -----------
    lambda_param : float
        Rate parameter of Poisson distribution (lambda)
    counts : array
        Array of observed counts
        
    Returns:
    --------
    float
        Log likelihood value
    """
    return np.sum(stats.poisson.logpmf(counts, lambda_param))

# Get counts from background - assuming counts is 1D array
counts_background = counts

# Define grid of lambda values to search
lambda_grid = np.linspace(1, 300, 1000)
log_likelihoods = []

# Compute log likelihood for each lambda value
for lambda_val in lambda_grid:
    ll = poisson_log_likelihood(lambda_val, counts_background)
    log_likelihoods.append(ll)
    
# Find optimal lambda
best_lambda = lambda_grid[np.argmax(log_likelihoods)]

# Plot likelihood landscape
plt.figure(figsize=(10,6))
plt.plot(lambda_grid, log_likelihoods)
plt.axvline(best_lambda, color='r', linestyle='--', 
            label=f'MLE lambda = {best_lambda:.2f}')
plt.axvline(np.mean(counts_background), color='g', linestyle='--',
            label=f'True lambda = {np.mean(counts_background):.2f}')
plt.xlabel('lambda')
plt.ylabel('Log Likelihood')
plt.title('Log Likelihood Landscape for Poisson Distribution')
plt.legend()
plt.grid(True)
plt.show()

# Print optimal lambda and compare to sample mean
print(f"MLE estimate of lambda: {best_lambda:.3f}")
print(f"Sample mean: {np.mean(counts_background):.3f}")

```


    
![png](Tutorial_2_output_24_0.png)
    


    MLE estimate of lambda: 73.131
    Sample mean: 73.000


As we can see from both the plot and the numerical values above, the maximum likelihood estimate (MLE) of $\lambda$ successfully recovers the true underlying $\lambda$ (sample mean) of our Poisson distribution. This demonstrates the power of maximum likelihood estimation as a parameter estimation technique. 

However, we nore that, we're finding the parameter value that maximizes the likelihood of observing our data. We made no assumptions about prior beliefs regarding $\lambda$. In Bayesian terms, we effectively used a uniformative prior, meaning we considered all $\lambda$ values equally likely before observing any data. This is certainly a simplification. We'll explore these Bayesian concepts in more detail when we discuss linear regression in upcoming sections.


## Conclusion

In this tutorial, we've covered several key concepts in probability theory through practical examples:
  
1. We learned how to generate and analyze random point distributions using NumPy
2. We explored fitting probability distributions using maximum likelihood estimation, particularly for the Poisson distribution
3. We demonstrated how MLE can accurately recover the true parameter ($\lambda$) of a Poisson distribution
4. We showed how statistical analysis can help identify clusters and outliers in point data, providing insights into spatial patterns

These techniques form the foundation for more sophisticated methods in data analysis and statistical inference throughout this course.

### Food for thought and further reading

1. Try different sample sizes and see how they affect the cluster detection
2. Implement additional probability distributions beyond Poisson. In fact in most cases in real applications it has been found that the negative binomial distribution is a better descriptor of the random count of stars. Do you know why that is the case?
3. Compare the computational efficiency of grid search vs optimization methods for finding MLE
4. Design false positive detection studies and learn how to calibrate the false positive rate


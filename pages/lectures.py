import streamlit as st
from app_utils.menu import menu

st.set_page_config(page_title="Tutor", 
                   page_icon="./images/tutor_favicon.png", layout="wide")

# Display Menu
menu('Lectures')

# Title
st.markdown("<h1 style='text-align: center; '>Lectures</h1>", unsafe_allow_html=True)

# Content
st.markdown("""
### [Lecture 1](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture1.pdf): Course Review and Machine Learning Taxonomy
- Preface and Course Overview
  - Growth of Astronomical Data Volume
  - Need for Automated Analysis
  - Balance of Theory and Practice
- Course Resources and Textbooks
  - Bishop's "Pattern Recognition and Machine Learning"
  - Ivezic's "Statistics, Data Mining, & Machine Learning in Astronomy"
  - Rasmussen & Williams' "Gaussian Processes for Machine Learning"
  - Bishop's "Deep Learning: Foundations and Concepts"
- Machine Learning Fundamentals
  - Definition and Core Concepts
  - Model Evaluation and Cross-validation
  - Underfitting vs Overfitting
- Taxonomy of Machine Learning
  - Supervised Learning: Regression and Classification
  - Unsupervised Learning
    - Dimension Reduction for Astrophysical Phenomena
    - Clustering in Astronomical Data
  - Brief Introduction to Reinforcement Learning

### [Lecture 2](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture2.pdf): Random Variables, Probability Distribution, and Bayesian Inference
- Deterministic vs Random Variables
  - Examples from Astronomical Measurements
  - Sources of Randomness in Observations
- Probability Theory Foundations
  - Probability Distributions
  - Independence and Conditional Probability
- Common Distributions in Astronomy
  - Gaussian Distribution and Error Analysis
  - Poisson Distribution for Count Data
  - Power Law Distribution in Astrophysical Systems
- Bayesian Framework
  - Bayes' Theorem and Its Implications
  - Prior and Posterior Distributions
  - Likelihood Functions
  - Scientific Inference and Extraordinary Claims

### [Lecture 3](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture3.pdf): Summary Statistics
- Moments of Distribution
  - Theoretical vs Sample Moments
  - Applications in Astronomical Data
- Statistical Expectations
  - Definition and Properties
  - Law of Total Expectation
- Variance Analysis
  - Law of Total Variance
  - Error Propagation
  - Covariance in Multiple Dimensions
- Multivariate Statistics
  - Correlation and Covariance Matrices
  - Linear Transformations of Random Variables
  - Applications to Astronomical Measurements

### [Lecture 4](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture4.pdf): Linear Regression and Maximum Likelihood
- Linear Regression in Astronomy
  - Power Laws and Log-Linear Relationships
  - Examples: M-σ Relation, Kennicutt-Schmidt Law
- Mathematical Framework
  - Linear Model Formulation
  - Basis Function Expansion
  - Feature Transformations
- Maximum Likelihood Estimation
  - Likelihood Function Construction
  - Analytical Solutions
  - Parameter Optimization
- Uncertainty Analysis
  - Error Estimation in Parameters
  - Confidence Intervals
  - Model Selection Criteria

### [Lecture 5](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture5.pdf): Bayesian Linear Regression
- Conjugate Prior Framework
  - Gaussian-Gaussian Conjugacy
  - Prior Selection and Impact
- Bayesian Parameter Inference
  - Posterior Distribution Derivation
  - Parameter Uncertainty Quantification
  - Marginalization Techniques
- Practical Applications
  - Regularization from Bayesian Perspective
  - Posterior Predictive Distribution
  - Model Comparison and Selection
- Implementation in Astronomy
  - Handling Measurement Uncertainties
  - Missing Data Treatment
  - Computational Considerations
            
### [Lecture 6](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture6.pdf): Linear Regression with Input Uncertainties
- Attenuation Bias in Astronomy
  - Impact of Input Uncertainties
  - Systematic Underestimation of Relationships
  - Examples in Astronomical Measurements
- Mathematical Framework
  - Joint Probability Treatment
  - True Values as Latent Variables
  - Maximum Likelihood Estimation
- Deming Regression
  - Correcting for Input Uncertainties
  - Analytical Solution
  - Connection to Standard Regression
- Practical Applications
  - Handling Measurement Errors
  - Impact on Parameter Estimation
  - Limitations and Extensions
            
### [Lecture 7](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture7.pdf): Classification and Logistic Regression
- Introduction to Classification
  - Differences from Regression
  - Binary Classification Framework
  - Probabilistic Approach to Classification
- Logistic Regression Fundamentals
  - Sigmoid Function and Log-odds
  - Linear Decision Boundaries
  - Connection to Gaussian Distributions
- Feature Engineering in Astronomy
  - Transforming Input Features
  - Common Astronomical Transformations
  - Impact on Model Performance
- Optimization Techniques
  - Gradient Descent Implementation
  - Learning Rate Scheduling
  - Batch Size Considerations
- Practical Considerations
  - Numerical Stability
  - Handling Outliers
  - Early Stopping and Validation

### [Lecture 8](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture8.pdf): Multi-Class Classification and Mutual Information
- Multi-Class Classification Framework
  - Limitations of Binary Classification Extensions
  - One-vs-Rest and One-vs-One Approaches
  - Handling Multiple Categories Simultaneously
- Softmax Function and Cross-Entropy
  - Probability Distribution over Classes
  - Decision Boundaries and Class Predictions
  - Numerical Stability Considerations
- Mutual Information
  - Statistical Dependence Measures
  - Comparison with Correlation
  - Applications in Feature Selection
- Implementation Strategies
  - Matrix Formulation
  - Gradient Computation
  - Mini-batch Processing

### [Lecture 9](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture9.pdf): Bayesian Logistic Regression
- Bayesian Framework for Classification
  - From Point Estimates to Parameter Distributions
  - Uncertainty Quantification in Decision Boundaries
  - Importance in Astronomical Classification
- Laplace Approximation
  - Gaussian Approximation of Posterior Distribution
  - Finding the MAP Estimate
  - Computing the Hessian Matrix
- Predictive Distribution
  - Dimensionality Reduction in Weight Space
  - Probit Function Approximation
  - Analytical Integration Solution
- Uncertainty Quantification
  - Automatic Confidence Modulation
  - Distance from Training Data
  - Applications in Novel Object Detection
- Practical Implementation
  - Gradient-Based Optimization
  - Numerical Stability Considerations
  - Handling High-Dimensional Feature Spaces

### [Lecture 10](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture10.pdf): Principal Component Analysis
- Introduction to Unsupervised Learning
  - Contrast with Supervised Learning
  - Dimension Reduction vs. Clustering
  - Importance in Astronomical Data Analysis
- Mathematical Foundation of PCA
  - Data as Realizations of Probability Distributions
  - Variance Maximization Perspective
  - Reconstruction Error Minimization
  - Connection to Eigenvectors and Eigenvalues
- Derivation through Lagrange Multipliers
  - Constrained Optimization Problem
  - Sequential Extraction of Components
  - Proof by Mathematical Induction
  - Orthogonality Constraints
- Efficient Implementation using SVD
  - Singular Value Decomposition
  - Computational Advantages
  - Connection to Covariance Matrix
  - Variance Explained Ratios
- Applications and Limitations
  - Selecting Number of Components
  - Multimodal Data Challenges
  - Physical Interpretability
  - Extensions and Alternatives

### [Lecture 11](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture11.pdf): Clustering with K-means and Gaussian Mixture Models
- Introduction to Clustering
  - Contrast with Dimension Reduction
  - Unsupervised Pattern Discovery
  - Applications in Astronomical Data Analysis
- K-means Algorithm
  - Mathematical Formulation
  - Expectation-Maximization Steps
  - Initialization Strategies and K-means++
  - Computational Complexity
- Gaussian Mixture Models (GMMs)
  - Probabilistic Framework
  - Soft vs Hard Assignment
  - Covariance Structure Options
  - Connection to K-means
- Parameter Estimation
  - Maximum Likelihood
  - EM Algorithm for GMMs
  - Convergence Properties
  - Initialization Strategies
- Model Selection
  - Choosing Number of Clusters
  - Bayesian Information Criterion (BIC)
  - Akaike Information Criterion (AIC)
  - Trade-offs in Model Complexity

### [Lecture 12](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture12.pdf): Sampling and Monte Carlo Methods
- Introduction to Sampling
  - Role in Bayesian Inference
  - Expectation Computation
  - Historical Context with Buffon's Needle
  - Connection to Previous Topics
- Grid-Based Sampling
  - Discretization Approach
  - Implementation Details
  - Curse of Dimensionality
  - Limitations and Trade-offs
- Inverse CDF Method
  - Mathematical Foundation
  - Probability Integral Transform
  - Implementation for Common Distributions
  - Multivariate Extensions
- Rejection Sampling
  - Geometric Interpretation
  - Proposal Distribution Selection
  - Acceptance-Rejection Mechanism
  - Efficiency Considerations
- Importance Sampling
  - Weighted Sampling Approach
  - Effective Sample Size (ESS)
  - Proposal Distribution Design
  - Variance Reduction Strategies
- Practical Applications
  - High-Dimensional Problems
  - Rare Event Sampling
  - Posterior Distribution Estimation
  - Connection to MCMC Methods

### [Lecture 13](https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture13.pdf): Markov Chain Monte Carlo
- Foundations of MCMC
  - Markov Chain Theory
  - Stationary Distributions
  - Transition Matrices
  - Convergence Properties
- Detailed Balance
  - Mathematical Framework
  - Flow Equilibrium
  - Sufficient Conditions
  - Proof of Stationarity
- Metropolis Algorithm
  - Proposal Distributions
  - Acceptance-Rejection Rules
  - Symmetric Proposals
  - Gaussian Random Walks
- Implementation in Astronomy
  - High-Dimensional Parameter Spaces
  - Complex Posterior Distributions
  - Multi-modal Problems
  - Efficiency Considerations
""")
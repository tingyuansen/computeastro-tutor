import streamlit as st
from app_utils.menu import menu

st.set_page_config(page_title="Tutor", 
                   page_icon="./images/tutor_favicon.png", layout="wide")

# Display Menu
menu('Tutorials')

# Title
st.markdown("<h1 style='text-align: center; '>Tutorials</h1>", unsafe_allow_html=True)

st.markdown("""
### [Tutorial 2](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_2): Probability Distributions and Cluster Detection
- Probability Theory Applications
  - Poisson Distribution in Star Counts
  - Joint and Conditional Distributions
  - Mutual Information Analysis
- Statistical Methods for Clustering
  - Background Density Estimation
  - Likelihood Function Construction
  - Maximum Likelihood Estimation
- Implementation in Astronomy
  - Stellar Cluster Detection
  - Handling Edge Effects
  - Bootstrap Error Analysis

### [Tutorial 3](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_3): Baryon Acoustic Oscillation Detection
- Statistical Analysis of BAO
  - Random Field Generation
  - Correlation Function Analysis
  - Signal Detection Methods
- Image Processing Techniques
  - Pixel Analysis
  - Noise Handling
  - Pattern Recognition
- Practical Applications
  - Survey Design Considerations
  - Data Quality Assessment
  - Statistical Significance Testing

### [Tutorial 4](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_4): Linear Regression with Stellar Spectra
- Linear Regression Fundamentals
  - Feature Engineering
  - Model Training and Validation
  - Performance Metrics
- Advanced Techniques
  - Regularization Methods
  - Basis Function Expansion
  - Cross-validation
- Astronomical Applications
  - Spectral Analysis
  - Temperature Prediction
  - Error Assessment

### [Tutorial 5](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_5): Understanding Uncertainty in Stellar Analysis
- Error Estimation Methods
  - Naive Error Analysis
  - Measurement Uncertainty Integration
  - Bayesian Framework Development
- Uncertainty Quantification
  - Parameter Uncertainty
  - Predictive Distributions
  - Calibration Assessment
- Model Improvements
  - Prior Selection
  - Heteroscedastic Noise Handling
  - Uncertainty Propagation
            
### [Tutorial 7](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_7): Logistic Regression - Red Clump Star Classification
- Logistic Regression Implementation
  - Sigmoid Function and Binary Classification
  - Mini-batch Gradient Descent
  - Hyperparameter Optimization
- Model Evaluation Techniques
  - Accuracy and Balanced Accuracy
  - Confusion Matrix Analysis
  - Decision Boundary Visualization
- Astronomical Applications
  - RC/RGB Star Classification
  - Feature Importance Analysis
  - Physical Interpretation of Results

### [Tutorial 9](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_9): Bayesian Logistic Regression for Star Classification
- Bayesian Framework Implementation
  - MAP Estimation
  - Laplace Approximation
  - Probit Approximation
  - Prior Distribution Selection
- Uncertainty Quantification
  - Parameter Uncertainty
  - Predictive Distribution
  - Uncertainty Factor (κ)
  - Decision Boundary Visualization
- Prior Strength Analysis
  - Weak vs Strong Priors
  - Impact on Predictions
  - Uncertainty Propagation
  - Model Regularization

### [Tutorial 10](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_10): Principal Component Analysis with Image Data
- Mathematical Foundations
  - SVD Decomposition
  - Variance Maximization
  - Dimensionality Reduction Theory
- Implementation with Pokémon Images
  - Eigen-Pokémon Visualization
  - Variance Explained Analysis
  - Image Reconstruction
  - Storage Efficiency
- Astronomical Applications
  - Galaxy Image Analysis
  - Eigen-galaxies Interpretation
  - Denoising Properties
  - Satellite Galaxy Filtering
- Practical Considerations
  - Component Selection
  - Reconstruction Quality
  - Limitations and Extensions

### [Tutorial 11](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_11): K-means and Gaussian Mixture Models
- Implementation from Scratch
  - K-means Algorithm Development
  - Gaussian Mixture Model Construction
  - Expectation-Maximization Steps
  - Model Selection with AIC/BIC
- Clustering Analysis
  - Initialization Strategies
  - Convergence Monitoring
  - Parameter Optimization
  - Uncertainty Quantification
- Astronomical Application
  - Sculptor Dwarf Galaxy Analysis
  - Chemical Abundance Patterns
  - Star Formation History
  - Population Identification
- Practical Considerations
  - Standardization Techniques
  - Visualization Methods
  - Performance Comparison
  - Model Selection Criteria

### [Tutorial 12](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_12): Sampling and Monte Carlo Methods
- Inverse CDF Sampling
  - Mathematical Foundations
  - Implementation for Exponential Distribution
  - Kroupa Initial Mass Function
  - Normalization and Transformation
- Rejection Sampling
  - Algorithm Development
  - Proposal Distribution Selection
  - Acceptance-Rejection Process
  - Efficiency Analysis
- Importance Sampling
  - Weight Calculation
  - Proposal Distribution Comparison
  - Mean Stellar Mass Estimation
  - Convergence Analysis
- Astronomical Applications
  - Stellar Mass Distribution
  - Population Synthesis
  - Statistical Properties
  - Method Comparison and Selection

### [Tutorial 13](https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_13): Markov Chain Monte Carlo
- Metropolis-Hastings Algorithm
  - Algorithm Implementation
  - Proposal Distribution Design
  - Acceptance-Rejection Mechanics
  - Stellar Parameter Estimation
- Gibbs Sampling
  - Multivariate Distribution Sampling
  - Conditional Distribution Analysis
  - Implementation Techniques
- MCMC Diagnostics
  - Chain Convergence Analysis
  - Burn-in Period Assessment
  - Autocorrelation Studies
  - Effective Sample Size Calculation
""")
# MAST6100 FINAL ASSESSMENT

This is my individual classification project

Online shoppers purchasing intention classification project by Jenny Patel

**PROJECT OVERVIEW**

This project investigates online shopper' purchasing intention using classification models in R. The objective is to predict whether a website visitor will generate a revenue transaction(purchase) based on various factors. This project applies 4 different classification approaches and evaluates their predictive performance to identify how effectively each model can distinguish between visitors who make a purchases and those who don't.

**PROJECT OBJECTIVE**

-   To understand the Online Shoppers Purchasing Intention data.

-   To perform quality checks and prepare data for modelling.

-   To perform EDA to identify relationships between explanatory variables and purchasing intention.

-   To develop classification models using different statistical and machine learning approach.

-   To evaluate and compare the models and hence finding the most efficient model to predict the purchasing intention.

**DATA DESCRIPTION**

The data used in this project is obtained from UCI Machine Learning Repository. The data contains information about online shopping sessions and visitor behaviour. (<https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>)

The dataset includes 12330 observations and 18 explanatory variables including a binary target variable - Revenue.

The target variable (Revenue) indicates whether a purchase has been made.

TRUE = The visitor completed the purchase.

FALSE = The visitor did not make a purchase.

**METHODOLOGY**

The project follows a classification modelling workflow consisting of data exploration, pre processing, model development and performance evaluation.

-   DATA PREPARATION

First we examine the original data structure and variable types and identify any missing or duplicate values. We investigate the distribution of target variables and explore the relationship between variables through summary statistics and visualization. This is conducted to understand the structure, characteristics and quality of data.

-   CLASSIFICATION MODELS

1.  Generalized linear models(GLM) - Logistic regression is used as a statistical classification method to estimate the probability that an online shopping session results in purchase.
2.  Linear Discriminant analysis (LDA) - LDA identifies linear combinations of explanatory variables to distinguish between different outcome classes. It aims to maximize separation between the purchasing and non purchasing groups while minimizing variation in each group.
3.  Random Forest - It is an ensemble learning method that combines multiple decision trees to produce predictions. It captures more complex relationships between explanatory variables.
4.  Deep learning - Neutral Network- It is used to investigate whether a deep learning approach can improve classification performance. The model can learn patterns and input variables through interconnected layers and use these to predict the probability purchase.

-   MODEL EVALUATION AND COMPARISON

The above classification models are evaluated using following performance measures:

1.  Accuracy: The proportion of all observations identified correctly.
2.  Precision: The proportion that all predicted purchases are actual purchases.
3.  Sensitivity: The proportion of actual purchases identified correctly.
4.  Specificity: The proportion of non purchases identified correctly.
5.  F1 score: Harmonic mean of precision and sensitivity.
6.  Confusion Matrix: A summary of correct and incorrect classifications.
7.  ROC curve and AUC: Measures the ability of a model to distinguish between the two outcome classes across different classification thresholds.

**PACKAGES USED**

1.  rlang
2.  dplyr
3.  ggplot2
4.  tidyverse
5.  caret
6.  randomForest
7.  MASS
8.  pROC
9.  car
10. nnet
11. tidyr

**REPOSITORY STRUCTURE**

1.  Data- contains the original dataset.
2.  Scripts - contains the R script with the code.
3.  Graphs - contains all the graphs produced throughout modelling.
4.  README.md - provides an overview for the project.
5.  .gitignore - specifies files that git should ignore.

**HOW TO RUN THE PROJECT**

-   Download the github repository.

-   Open the MAST6100-FINAL-ASSESSMENT.Rproj in Rstudio.

-   Ensure all the required packages are installed.

-   Open scripts folder and run the script to perform the project.

**EXPECTED OUTCOME**

The analysis will provide insights into predictive performance of GLM, LDA, Random Forest and neutral network. The final comparison will highlight the relative performance of the approaches and identify potential limitations when predicting purchasing behaviour.

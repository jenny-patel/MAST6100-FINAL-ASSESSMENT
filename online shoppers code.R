install.packages("rlang")
packageVersion("rlang")
data<-(online_shoppers_intention)
head(data)
dim(data)
names(data)
str(data)
summary(data)
#data quality checks 
#check for missing values
missingvalues<-colSums(is.na(data))
print(missingvalues)
sum(is.na(data)) #total missing values
#check for duplicate observations
duplicatevalues<-sum(duplicated(data))
print(duplicatevalues)
#check for unique values 
uniquevalues<-sapply(data,function(x) length(unique(x)))
print(uniquevalues)
#target variable distribution
table(data$Revenue)
#percentages 
prop.table(table(data$Revenue))*100
#summary of the data ****
summary(dplyr::select(data,dplyr::where(is.numeric)))
#check for categorical data 
categorical_variables<-c("Month","OperatingSystems","Browser","Region","TrafficType","VisitorType","Weekend")
lapply(data[categorical_variables],table)
#data cleaning 
data$Revenue<-factor(data$Revenue,levels=c(FALSE,TRUE)) #convert revenue into factor 
#convert categorical predictors into factors 
data[categorical_variables]<-lapply(data[categorical_variables],factor)
#updated structure of data 
str(data)
#check for missing values again 
sum(is.na(data))
install.packages(c("tidyverse","caret","randomForest","MASS","pROC","car","keras3"))
library(tidyverse)
library(caret)
library(randomForest)
library(MASS)
library(pROC)
library(car)
library(keras3)
set.seed(123)
model_data<-data %>% dplyr::select(-PageValues)
head(model_data)
names(model_data)
#remove missing values 
rows_before<-nrow(model_data)
model_data<-na.omit(model_data)
rows_removed<-rows_before -nrow(model_data)
print(rows_removed)
dim(model_data)
#exploratory data analysis 
#purchase and non purchase graph 
g1<-ggplot(data,aes(x=Revenue,fill=Revenue))+geom_bar()+labs(title="Distribution of Purchase Outcome",x="Prchase Outcome",y="Number of Sessions")+theme_minimal()+theme(legend.position ="none")
print(g1)
#purchase proportion by visitor type 
g2<-ggplot(data,aes(x=VisitorType,fill=Revenue))+geom_bar(position="fill")+labs(title="Purchase Proportion by visitor type",x="Visitor type",y="Proportion")+theme_minimal()
print(g2)
#purchase proportion by month 
g3<-ggplot(data,aes(x=Month,fill= Revenue))+geom_bar(position ="fill")+labs(title="Purchase Proportion by Month",x="Month",y="Proportion")+theme_minimal()
print(g3)
#product related browsing duration 
g4<-ggplot(data,aes(x=Revenue, y=ProductRelated_Duration,fill=Revenue))+geom_boxplot()+labs(title="Product page duration by purchase outcome",x="purchase outcome",y="Duration in seconds")+theme_minimal()+theme(legend.position ="none")
print(g4)
#bounce rates by purchase outcomes 
g5<-ggplot(data,aes(x=Revenue,y=BounceRates,fill=Revenue))+geom_boxplot()+labs(title="Bounce Rates by purchase outcome",x="Purchase outcome",y="Bounce Rate")+theme_minimal()+theme(legend.position ="none")
print(g5)
#exit rates by purchase outcome
g6<-ggplot(data,aes(x=Revenue,y=ExitRates,fill=Revenue))+geom_boxplot()+labs(title="Exit Rates by purchase Outcome",x="Purchase Outcome",y="Exit Rate")+theme_minimal()+theme(legend.position = "none")
print(g6)
#correlation between numerical variables 
numeric_data<-(dplyr::select(data,dplyr::where(is.numeric)))
library(dplyr)
correlation_matrix<-cor(numeric_data,use="complete.obs")
print(round(correlation_matrix,2))
correlation_long<-as.data.frame(as.table(correlation_matrix))
g7<-ggplot(correlation_long,aes(Var1,Var2,fill=Freq))+geom_tile()+scale_fill_gradient2(low="red",mid="white",high="purple",midpoint=0)+labs(title="Correlation heatmap",x=" ",y=" ",fill="Correlation")+theme_minimal()+theme(axis.text.x=element_text(angle=45,hjust=1))
print(g7)
#splitting data into training and testing data 
set.seed(123)
train_index<-createDataPartition(model_data$Revenue,p=0.80,list=FALSE)
train_data<-model_data[train_index, ]
test_data<-model_data[-train_index, ]
dim(train_data)
dim(test_data)
#check purchase proportion 
prop.table(table(train_data$Revenue))
prop.table(table(test_data$Revenue))
#MODEL 1 GLM - logistic regression 
glm_model<-glm(Revenue~.,data=train_data,family=binomial(link="logit"))
summary(glm_model)
#check multicollinearity using VIF 
glm_vif<-car::vif(glm_model)
print(glm_vif)
#predict probabilities on testing data 
glm_probabilty<-predict(glm_model,newdata=test_data,type="response")
#convert probabilities into predicted class
glm_prediction<-ifelse(glm_probabilty>=0.5,"TRUE","FALSE")
glm_prediction<-factor(glm_prediction,levels=c("FLASE","TRUE"))
actual_revenue<-factor(test_data$Revenue,levels=c("FALSE","TRUE"))
#confusion matrix 
glm_cm<-caret::confusionMatrix(data=glm_prediction,reference=actual_revenue,positive="TRUE")
print(glm_cm)
#MODEL 2 LINEAR DISCRIMINANT ANALYSIS 
#ensuring revenue is a factor 
train_data$Revenue<-factor(train_data$Revenue,levels=c("FALSE","TRUE"))
test_data$Revenue<-factor(test_data$Revenue,levels=c("FALSE","TRUE"))
#create dummy variables using training data
dummy_model<-caret::dummyVars(Revenue~.,data=train_data,fullRank=TRUE)
#apply same transformation to both datasets
lda_train<-predict(dummy_model,newdata=train_data)
lda_test<-predict(dummy_model,newdata=test_data)
dim(lda_train)
dim(lda_test)
#remove zero variance predictors 
zv<-caret::nearZeroVar(lda_train)
if(length(zv)>0){
  lda_train<-lda_train[,-zv,drop=FALSE]
  lda_test<-lda_test[,-zv,drop=FALSE]
  print("zero variance predictors removed")
} else {
  print("no zero variance predictors found")
}
#remove linear combinations
linear_combinations<-caret::findLinearCombos(as.matrix(lda_train))
if(!is.null(linear_combinations$remove)&&
   length(linear_combinations$remove)>0){
  columns_to_remove<-linear_combinations$remove
  lda_train<-lda_train[
    ,-columns_to_remove,
    drop=FALSE
  ]
  lda_test<-lda_test[
    ,-columns_to_remove,
    drop=FALSE
  ]
  print("Linear combinations removed")
} else{
  print("no linear combination found")
}
#check if both datasets have identical predictors 
stopifnot(identical(names(lda_train),names(lda_test)))
print("training and testing predictors match")
#standardize the predictors 
lda_scaling<-caret::preProcess(lda_train,method=c("center","scale"))
lda_train_scaled<-predict(lda_scaling,lda_train)
lda_test_scaled<-predict(lda_scaling,lda_test)
dim(lda_train_scaled)
dim(lda_test_scaled)
#lda model fitting
lda_model<- MASS::lda(x=lda_train_scaled,grouping=train_data$Revenue)
print(lda_model)
#lda predictions
lda_predictions<-predict(lda_model,newdata=lda_test_scaled)
#predicted classes
lda_predictions<-factor(lda_predictions$class,levels=c("FALSE","TRUE"))
#predicted purchase probabilities 
lda_prob<-lda_predictions$posterior[,"TRUE"]
head(lda_class)
head(lda_prob)
#confusion matrix
actual_revenue<-factor(test_data$Revenue,levels=c("FALSE","TRUE"))
lda_cm<-caret::confusionMatrix(data=lda_class,reference=actual_revenue,positive="TRUE")
print(lda_cm)
#MODEL 3 RANDOM FORESTS 
set.seed(123)
rf_model<-randomForest(Revenue~.,data=train_data,ntree=500,importance=TRUE)
print(rf_model)
#predict probabilities 
rf_probability<-predict(rf_model,newdata=test_data,type="prob")[,"TRUE"]
#predict classes 
rf_prediction<-ifelse(rf_probability>=0.5,"TRUE","FALSE")
rf_prediction<-factor(rf_prediction,levels=c("FALSE","TRUE"))
#confusion matrix
rf_cm<-caret::confusionMatrix(rf_prediction,test_data$Revenue,positive="TRUE")
print(rf_cm)
#variable importance 
importance(rf_model)
#plot variable importance 
g8<-varImpPlot(rf_model,main="Random Forest Variable Importance")
#MODEL 4 DEEP LEARNING MODEL 
keras3::install_keras(backend="tensorflow")
install.packages("reticulate")
reticulate::install_python(version="3.11")
library(reticulate)
py_config()
keras3::install_keras("tensorflow")
set.seed(123)
validation_index<-caret::createDataPartition(train_data$Revenue,p=0.80,list=FALSE)
dl_train_data<-train_data[validation_index, ]
dl_validation_data<-train_data[-validation_index, ]
#keep test data separate 
dl_test_data<-test_data
#convert categorical predictors into dummy variables 
deep_dummy<-caret::dummyVars(Revenue~.,data=dl_train_data,fullRank=TRUE)
x_train<-predict(deep_dummy,newdata=dl_train_data)
x_validation<-predict(deep_dummy,newdata=dl_validation_data)
x_test<-predict(deep_dummy,newdata=dl_test_data)
#convert into data frames 
x_train<-as.data.frame(x_train)
x_validation<-as.data.frame(x_validation)
x_test<-as.data.frame(x_test)
#remove zero variance predictors 
zv<-caret::nearZeroVar(x_train)
if(length(zv)>0){
  x_train<-x_train[,-zv,drop=FALSE]
  x_validation<-x_validation[,-zv,drop=FALSE]
  x_test<-x_test[,-zv,drop=FALSE]
}
stopifnot(
  identical(names(x_train),names(x_validation)),
  identical(names(x_train),names(x_test))
  )
#standardize predictors 
deep_scaled<-caret::preProcess(x_train,method=c("center","scale"))
x_train<-predict(deep_scaled,x_train)
x_validation<-predict(deep_scaled,x_validation)
x_test<-predict(deep_scaled,x_test)
#convert predictors into matrices 
x_train<-as.matrix(x_train)
x_validation<-as.matrix(x_validation)
x_test<-as.matrix(x_test)
#convert target variables into 0 and 1 
y_train<-as.numeric(dl_train_data$Revenue=="TRUE")
y_validation<-as.numeric(dl_validation_data$Revenue=="TRUE")
y_test<-as.numeric(dl_test_data$Revenue=="TRUE")
#define class weights 
class_weights<-list("0"=1,"1"=sum(y_train==0)/sum(y_train==1))
print(class_weights)
#build neutral network 
set.seed(123)
keras3::set_random_seed(123)
library(reticulate)
reticulate::py_config()
reticulate::install_python(version="3.11")
library(reticulate)
reticulate::use_python(reticulate::install_python(version="3.11"),required=TRUE)
reticulate::py_config()
reticulate::use_python(
  "C:/Users/jenny/AppData/Local/r-reticulate/r-reticulate/pyenv/pyenv-win/versions/3.11.9/python.exe",
  required = TRUE
)
reticulate::py_config()
keras3::install_keras(backend="tensorflow")
set.seed(123)
keras3::set_random_seed(123)
reticulate::py_config()
reticulate::py_list_packages()
reticulate::import("tensorflow")
#deep learning model 
install.packages("nnet")
install.packages("caret")
install.packages("pROC")
library(nnet)
library(caret)
library(pROC)
# Make sure Revenue is a factor
train_data$Revenue <- factor(
  train_data$Revenue,
  levels = c("FALSE", "TRUE")
)

test_data$Revenue <- factor(
  test_data$Revenue,
  levels = c("FALSE", "TRUE")
)

# Convert categorical predictors into dummy variables
dummy_model <- caret::dummyVars(
  Revenue ~ .,
  data = train_data,
  fullRank = TRUE
)

x_train <- predict(dummy_model, newdata = train_data)
x_test <- predict(dummy_model, newdata = test_data)

x_train <- as.data.frame(x_train)
x_test <- as.data.frame(x_test)
#scale the predictors 
scaler <- caret::preProcess(
  x_train,
  method = c("center", "scale")
)

x_train <- predict(scaler, x_train)
x_test <- predict(scaler, x_test)
set.seed(123)

deep_model <- nnet::nnet(
  x = as.matrix(x_train),
  y =nnet::class.ind(train_data$Revenue),
  size = 10,
  decay = 0.01,
  maxit = 300,
  softmax = TRUE,
  trace = TRUE,
  MaxNWts = 10000
)
deep_probability <- predict(
  deep_model,
  newdata = as.matrix(x_test),
  type = "raw"
)

deep_probability <- as.vector(deep_probability[, "TRUE"])

deep_prediction <- ifelse(
  deep_probability >= 0.5,
  "TRUE",
  "FALSE"
)

deep_prediction <- factor(
  deep_prediction,
  levels = c("FALSE", "TRUE")
)
deep_cm <- caret::confusionMatrix(
  data = deep_prediction,
  reference = test_data$Revenue,
  positive = "TRUE"
)

print(deep_cm)
#model comparison 
actual<-factor(test_data$Revenue,levels=c("FALSE","TRUE"))
#function to calculate model performance 
evaluate_model <- function(prediction, probability, actual) {
  
  # Ensure predictions are factors
  prediction <- factor(
    prediction,
    levels = c("FALSE", "TRUE")
  )
  
  # Calculate confusion matrix
  cm <- caret::confusionMatrix(
    data = prediction,
    reference = actual,
    positive = "TRUE"
  )
  
  # Extract performance measures
  accuracy <- as.numeric(cm$overall["Accuracy"])
  sensitivity <- as.numeric(cm$byClass["Sensitivity"])
  specificity <- as.numeric(cm$byClass["Specificity"])
  precision <- as.numeric(cm$byClass["Pos Pred Value"])
  
  # Calculate F1 score
  f1 <- ifelse(
    is.na(precision) || is.na(sensitivity) ||
      (precision + sensitivity) == 0,
    NA,
    2 * precision * sensitivity /
      (precision + sensitivity)
  )
  
  # Calculate ROC and AUC
  roc_result <- pROC::roc(
    actual,
    as.numeric(probability),
    levels = c("FALSE", "TRUE"),
    direction = "<",
    quiet = TRUE
  )
  
  auc_value <- as.numeric(pROC::auc(roc_result))
  
  # Return results
  return(data.frame(
    Accuracy = accuracy,
    Sensitivity = sensitivity,
    Specificity = specificity,
    Precision = precision,
    F1 = f1,
    AUC = auc_value
  ))
}
#evaluate each model 
glm_results<-evaluate_model(glm_prediction,glm_probabilty,actual)
lda_reslts<-evaluate_model(lda_predictions,lda_prob,actual)
rf_results<-evaluate_model(rf_prediction,rf_probability,actual)
deep_results<-evaluate_model(deep_prediction,deep_probability,actual)
#combine all 4 models 
comparison<-rbind(cbind(Model="GLM",glm_results),cbind(Model="LDA",lda_reslts),cbind(Model="Random Forest",rf_results),cbind(Model="Neutral network",deep_results))
print(comparison)
#rank models according to auc
comparison<-comparison[order(as.numeric(comparison$AUC),decreasing=TRUE),]
print(comparison)
#comparison plot 
library(tidyr)
comparison_plot<-tidyr::pivot_longer(comparison,cols=-Model,names_to="Metric",values_to="Score")
library(ggplot2)
g9<-ggplot(comparison_plot,aes(x=Model,y=Score,fill=Model))+geom_col(position="dodge")+facet_wrap(~Metric,scales="free_y")+labs(title="Classification Model Performance comparison",x="Classification model",y="Performance score")+theme_minimal()+theme(legend.position ="none",axis.text.x=element_text(angle=30,hjust=1),plot.title=element_text(hjust=0.5,face="bold"))
print(g9)
#ROC curve comparison 
#calculate roc curve for all four models 
roc_glm<-pROC::roc(test_data$Revenue,glm_probabilty,levels=c("FALSE","TRUE"),direction="<",quiet=TRUE)
roc_lda<-pROC::roc(test_data$Revenue,lda_prob,levels=c("FALSE","TRUE"),direction="<",quiet=TRUE)
roc_rf<-pROC::roc(test_data$Revenue,rf_probability,levels=c("FALSE","TRUE"),direction="<",quiet=TRUE)
roc_deep<-pROC::roc(test_data$Revenue,deep_probability,levels=c("FALSE","TRUE"),direction="<",quiet=TRUE)
#calculate AUC values 
auc_glm<-as.numeric(pROC::auc(roc_glm))
auc_lda<-as.numeric(pROC::auc(roc_lda))
auc_rf<-as.numeric(pROC::auc(roc_rf))
auc_deep<-as.numeric(pROC::auc(roc_deep))
#create roc data for plotting 
roc_data<-data.frame(FPR=c(1-roc_glm$specificities,1-roc_lda$specificities,1-roc_rf$specificities,1-roc_deep$specificities),TPR=c(roc_glm$sensitivities,roc_lda$sensitivities,roc_rf$sensitivities,roc_deep$sensitivities),
                     Model=c(rep(paste0("GLM(AUC=",round(auc_glm,3),")"),
                                 length(roc_glm$sensitivities)),
                             rep(paste0("LDA(AUC=",round(auc_lda,3),")"),
                                 length(roc_lda$sensitivities)),
                             rep(paste0("Random Forest(AUC=",round(auc_rf,3),")"),
                                 length(roc_rf$sensitivities)),
                             rep(paste0("Neutral Network(AUC=",round(auc_deep,3),")"),
                                 length(roc_deep$sensitivities))))
g10<-ggplot(roc_data,aes(x=FPR,Y=TPR,colour=Model))+geom_line(linewidth=1)+geom_abline(intercept=0,slope=1,linetype="dashed",colour="grey")+labs(title="ROC curve comparing all 4 models",x="False positive rate",y="True positive rate",colour="Classification Model")+coord_equal()+theme_minimal()+theme(plot.title=element_text(hjust=0.5,face="bold"),legend.position="bottom")
print(g10)

# =====================================================
# STEP 14: ROC CURVE COMPARISON
# =====================================================

library(pROC)
library(ggplot2)

# Calculate ROC curves
roc_glm <- pROC::roc(
  test_data$Revenue, glm_probabilty,
  levels = c("FALSE", "TRUE"),
  direction = "<", quiet = TRUE
)

roc_lda <- pROC::roc(
  test_data$Revenue, lda_prob,
  levels = c("FALSE", "TRUE"),
  direction = "<", quiet = TRUE
)

roc_rf <- pROC::roc(
  test_data$Revenue, rf_probability,
  levels = c("FALSE", "TRUE"),
  direction = "<", quiet = TRUE
)

roc_deep <- pROC::roc(
  test_data$Revenue, deep_probability,
  levels = c("FALSE", "TRUE"),
  direction = "<", quiet = TRUE
)

# Convert ROC curves into data frames
roc_glm_data <- data.frame(
  FPR = 1 - roc_glm$specificities,
  TPR = roc_glm$sensitivities,
  Model = "GLM"
)

roc_lda_data <- data.frame(
  FPR = 1 - roc_lda$specificities,
  TPR = roc_lda$sensitivities,
  Model = "LDA"
)

roc_rf_data <- data.frame(
  FPR = 1 - roc_rf$specificities,
  TPR = roc_rf$sensitivities,
  Model = "Random Forest"
)

roc_deep_data <- data.frame(
  FPR = 1 - roc_deep$specificities,
  TPR = roc_deep$sensitivities,
  Model = "Neural Network"
)

# Combine all ROC data
roc_data <- rbind(
  roc_glm_data,
  roc_lda_data,
  roc_rf_data,
  roc_deep_data
)

# Calculate AUC
auc_glm <- round(as.numeric(pROC::auc(roc_glm)), 3)
auc_lda <- round(as.numeric(pROC::auc(roc_lda)), 3)
auc_rf <- round(as.numeric(pROC::auc(roc_rf)), 3)
auc_deep <- round(as.numeric(pROC::auc(roc_deep)), 3)

# Add AUC to legend labels
roc_data$Model <- factor(
  roc_data$Model,
  levels = c(
    "GLM", "LDA", "Random Forest", "Neural Network"
  ),
  labels = c(
    paste0("GLM (AUC = ", auc_glm, ")"),
    paste0("LDA (AUC = ", auc_lda, ")"),
    paste0("Random Forest (AUC = ", auc_rf, ")"),
    paste0("Neural Network (AUC = ", auc_deep, ")")
  )
)

# Create ROC plot
p10 <- ggplot(
  roc_data,
  aes(x = FPR, y = TPR, colour = Model)
) +
  geom_line(linewidth = 1) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed"
  ) +
  labs(
    title = "ROC Curve Comparison of Four Models",
    x = "False Positive Rate (1 - Specificity)",
    y = "True Positive Rate (Sensitivity)",
    colour = "Model"
  ) +
  coord_equal() +
  theme_minimal() +
  theme(
    plot.title = element_text(
      hjust = 0.5,
      face = "bold"
    ),
    legend.position = "bottom"
  )

# Display plot
print(p10)

###############################################
# Bank Telemarketing Success Prediction in R
# Logistic Regression Machine Learning Project
# Author: Dixant Jadhav
###############################################

# Load required libraries
library(readxl)
library(tidyverse)
library(ggplot2)
library(caret)
library(psych)
library(dplyr)
library(car)

# Load dataset
BankMarkData <- read_excel("banksv.xlsx")
backup <- BankMarkData
summary(BankMarkData)

##################################################
# Data Quality & Cleaning
##################################################

# Age: fix unrealistic values
BankMarkData <- BankMarkData %>%
  mutate(age = ifelse(age < 18 | age > 65, mean(age), age))

# Job: standardize labels
BankMarkData <- BankMarkData %>%
  mutate(job = recode(job,
                      "admin." = "admin",
                      "blue-collar" = "bluecollar",
                      "self-employed" = "selfemployed"))

# Education: standardize labels
BankMarkData <- BankMarkData %>%
  mutate(education = recode(education,
                            "basic.4y" = "basic4y",
                            "basic.6y" = "basic6y",
                            "basic.9y" = "basic9y",
                            "professional.course" = "professionalcourse",
                            "university.degree" = "universitydegree",
                            "high.school" = "highschool"))

# Default: change 'n' to 'no'
BankMarkData <- BankMarkData %>%
  mutate(default = ifelse(default == "n", "no", default))

# Month: standardize labels
BankMarkData <- BankMarkData %>%
  mutate(month = ifelse(month == "march", "mar", month))

# Pdays: replace NA with 999
BankMarkData <- BankMarkData %>%
  mutate(pdays = replace(pdays, is.na(pdays), 999))

# Convert all character variables to factors
BankMarkData <- BankMarkData %>%
  mutate_if(is.character, as.factor)

summary(BankMarkData)

##################################################
# Data Visualizations
##################################################

# Age histograms by education and contact type
ggplot(BankMarkData %>% filter(subscribed == "yes"),
       aes(x = age)) +
  geom_histogram(color = "green") +
  facet_grid(contact ~ education) +
  labs(title = "Age histograms by Education and Contact",
       x = "Customer Age", y = "Subscribed Users")

# Employment variation rate vs outcome
ggplot(BankMarkData, aes(x = emp.var.rate, fill = poutcome)) +
  geom_bar() +
  ggtitle("Subscriptions by Employment Variation Rate and Outcome") +
  ylab("Count of Customers Subscribed")

# Day of week vs contact method
ggplot(BankMarkData, aes(x = day_of_week, fill = contact)) +
  geom_bar() +
  ggtitle("Subscriptions by Day of Week and Contact Method") +
  ylab("Count of Customers Subscribed")

# Month vs default status
ggplot(BankMarkData, aes(x = month, fill = default)) +
  geom_bar() +
  ggtitle("Subscriptions by Month and Default Status") +
  ylab("Count of Customers Subscribed")

##################################################
# Chi-Square Tests
##################################################
chisq.test(BankMarkData$pdays, BankMarkData$pdays, correct = FALSE)
chisq.test(BankMarkData$emp.var.rate, BankMarkData$emp.var.rate, correct = FALSE)
chisq.test(BankMarkData$nr.employed, BankMarkData$nr.employed, correct = FALSE)
chisq.test(BankMarkData$day_of_week, BankMarkData$day_of_week, correct = FALSE)
chisq.test(BankMarkData$month, BankMarkData$month, correct = FALSE)

##################################################
# Train-Test Split
##################################################
set.seed(1234)
IndexBankMarkData <- createDataPartition(BankMarkData$subscribed, p = 0.8, list = FALSE)
TrainBankMarkData <- BankMarkData[IndexBankMarkData, ]
TestBankMarkData <- BankMarkData[-IndexBankMarkData, ]

##################################################
# Logistic Regression Models
##################################################

# Function to train, predict, and evaluate logistic regression models
train_and_evaluate <- function(formula) {
  model <- glm(formula, family = "binomial", data = TrainBankMarkData)
  predictions <- predict(model, TestBankMarkData, type = "response")
  class_pred <- as.factor(ifelse(predictions > 0.5, "yes", "no"))
  print(summary(model))
  print(postResample(class_pred, TestBankMarkData$subscribed))
  return(model)
}

# Build models
MODEL1 <- train_and_evaluate(subscribed ~ job + contact + age + education + cons.price.idx + pdays)
MODEL2 <- train_and_evaluate(subscribed ~ job + contact + age + education + cons.price.idx + pdays + emp.var.rate)
MODEL3 <- train_and_evaluate(subscribed ~ job + contact + age + education + cons.price.idx + pdays + emp.var.rate + nr.employed)
MODEL4 <- train_and_evaluate(subscribed ~ job + contact + age + education + cons.price.idx + pdays + emp.var.rate + nr.employed + day_of_week)
MODEL5 <- train_and_evaluate(subscribed ~ job + contact + age + education + cons.price.idx + pdays + emp.var.rate + nr.employed + day_of_week + month)
MODEL6 <- train_and_evaluate(subscribed ~ job + contact + age + education + cons.price.idx + pdays + emp.var.rate + nr.employed + day_of_week + month + poutcome)

# Odds Ratios for final model
exp(MODEL6$coefficients)

# Confusion Matrix
confusionMatrix(data = as.factor(ifelse(predict(MODEL6, TestBankMarkData, type = "response") > 0.5, "yes", "no")),
                TestBankMarkData$subscribed)

##################################################
# Assumption Checks
##################################################
TrainBankMarkData$standardResidual <- rstandard(MODEL6)
sum(TrainBankMarkData$standardResidual > 1.96)

TrainBankMarkData$cook <- cooks.distance(MODEL6)
sum(TrainBankMarkData$cook > 1)

vif(MODEL6)

# Linearity of the logit
TrainBankMarkData$pdayslogit <- log(TrainBankMarkData$pdays) * TrainBankMarkData$pdays
TrainBankMarkData$cons.price.idxlogit <- log(TrainBankMarkData$cons.price.idx) * TrainBankMarkData$cons.price.idx
TrainBankMarkData$nr.employedlogit <- log(TrainBankMarkData$nr.employed) * TrainBankMarkData$nr.employed
TrainBankMarkData$agelogit <- log(TrainBankMarkData$age) * TrainBankMarkData$age
TrainBankMarkData$emp.var.ratelogit <- log(TrainBankMarkData$emp.var.rate) * TrainBankMarkData$emp.var.rate

MODEL7 <- train_and_evaluate(subscribed ~ loan + housing + default + pdays + cons.conf.idx + month +
                                euribor3m + nr.employed + emp.var.rate + day_of_week + poutcome +
                                pdayslogit + nr.employedlogit + agelogit + cons.price.idxlogit)

##################################################
# END
##################################################

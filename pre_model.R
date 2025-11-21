# 利用训练集CKD:GSE104954;RCC:GSE53000构建Logistic regression、Random Forest、SVM共病预测模型
# 验证集CKD:GSE104948;RCC:GSE53757验证并比较预测效能，得到预测效能最好的模型

#### 1.加载数据GSE53000----------
load('/统计/analysis/CKD-RCC-data/GSE53000.RData')
# 提取变量
gene_data <- expr[c('C3', 'NNMT', 'CYP27B1'), ]
pd_data <- pd[, c('tissue:ch1')]
gene_data <- as.data.frame(t(gene_data))
# 合并
pre_data <- cbind(gene_data, pd_data)
# 更改变量值
pre_data$state <- ifelse(pre_data$pd_data == 'normal adult kidney', 0, 1)
pre_data <- pre_data[, c(1,2,3,5)]

#### 2.构建模型 -----
# 训练并比较 Logistic / Random Forest / SVM 模型
set.seed(123)

# 载入包（如无则提示安装）
library(caret); library(pROC); library(randomForest); library(kernlab)

# 准备数据（假设 pre_data 已存在，列为 C3, NNMT, CYP27B1, age, sex, state）
# 转换状态为因子，保证阳性类别命名为 "case"
pre_data$state_f <- factor(ifelse(pre_data$state==1, "case", "control"), levels=c("control","case"))

# 去除含 NA 的样本（如有）
pre_data <- na.omit(pre_data)

# 选择预测变量
predictors <- c("C3","NNMT","CYP27B1")

# 划分训练/测试集（70/30）
trainIndex <- createDataPartition(pre_data$state_f, p = 0.7, list = FALSE)
train <- pre_data[trainIndex, ]
test  <- pre_data[-trainIndex, ]

# 预处理：中心化与标准化基于训练集
preProcValues <- preProcess(train[, predictors], method = c("center","scale"))
train_pp <- predict(preProcValues, train[, predictors])
test_pp  <- predict(preProcValues, test[, predictors])

# 将处理后的预测变量与因变量合并
train_df <- data.frame(train_pp, state = train$state_f)
test_df  <- data.frame(test_pp,  state = test$state_f)

# 训练控制：5折交叉验证，重复3次，输出 ROC
ctrl <- trainControl(method = "repeatedcv",
                     number = 5,
                     repeats = 3,
                     classProbs = TRUE,
                     summaryFunction = twoClassSummary,
                     savePredictions = "final")

# 1) Logistic regression
set.seed(123)
model_glm <- train(state ~ ., data = train_df,
                   method = "glm",
                   family = binomial,
                   metric = "ROC",
                   trControl = ctrl)

# 2) Random Forest
set.seed(123)
model_rf <- train(state ~ ., data = train_df,
                  method = "rf",
                  metric = "ROC",
                  trControl = ctrl,
                  tuneLength = 5)

# 3) SVM (radial)
set.seed(123)
model_svm <- train(state ~ ., data = train_df,
                   method = "svmRadial",
                   metric = "ROC",
                   trControl = ctrl,
                   tuneLength = 5)

# 在测试集上评估：概率、预测、AUC、混淆矩阵
eval_model <- function(model, test_df){
  prob <- predict(model, newdata = test_df, type = "prob")[, "case"]
  pred <- predict(model, newdata = test_df)
  rocobj <- roc(response = test_df$state, predictor = prob, levels = c("control","case"))
  auc_val <- auc(rocobj)
  cm <- confusionMatrix(pred, test_df$state, positive = "case")
  list(model = model, auc = as.numeric(auc_val), roc = rocobj, cm = cm)
}

res_glm <- eval_model(model_glm, test_df)
res_rf  <- eval_model(model_rf, test_df)
res_svm <- eval_model(model_svm, test_df)

# 输出结果简表
results_summary <- data.frame(
  model = c("Logistic", "RandomForest", "SVM"),
  AUC = c(res_glm$auc, res_rf$auc, res_svm$auc),
  Accuracy = c(res_glm$cm$overall["Accuracy"], res_rf$cm$overall["Accuracy"], res_svm$cm$overall["Accuracy"])
)
print(results_summary)

# 打印混淆矩阵与 AUC 详细信息
print("Logistic - Confusion Matrix:")
print(res_glm$cm)
print(paste("AUC:", round(res_glm$auc,3)))

print("RandomForest - Confusion Matrix:")
print(res_rf$cm)
print(paste("AUC:", round(res_rf$auc,3)))

print("SVM - Confusion Matrix:")
print(res_svm$cm)
print(paste("AUC:", round(res_svm$auc,3)))

# 比较交叉验证结果（resamples）
model_list <- list(Logistic = model_glm, RF = model_rf, SVM = model_svm)
resamps <- resamples(model_list)
summary(resamps)
# 可视化：dotplot(resamps)
# 保存所有模型
save_dir <- "d:/统计/analysis/CKD-RCC-data/"
if (!dir.exists(save_dir)) dir.create(save_dir, recursive = TRUE)

saveRDS(model_glm, file = file.path(save_dir, "model_glm.rds"))
saveRDS(model_rf,  file = file.path(save_dir, "model_rf.rds"))
saveRDS(model_svm, file = file.path(save_dir, "model_svm.rds"))
# 若存在单独的 preProcValues（训练时外部做的 center/scale），也保存
if (exists("preProcValues")) saveRDS(preProcValues, file = file.path(save_dir, "preProcValues.rds"))
message("已保存 models: model_glm.rds, model_rf.rds, model_svm.rds (和 preProcValues.rds 如存在)")

# 保存最佳模型（按测试集 Accuracy）
# best_idx <- which.max(results_summary$Accuracy)
# best_model_name <- as.character(results_summary$model[best_idx])
# best_model <- switch(best_model_name,
#                      Logistic = model_glm,
#                      RandomForest = model_rf,
#                      SVM = model_svm)
# saveRDS(best_model, file = "d:/统计/analysis/CKD-RCC-data/best_model.rds")
# message("Best model: ", best_model_name, " saved to d:/统计/analysis/CKD-RCC-data/best_model.rds")
 
# 导出测试集预测结果
test_out <- data.frame(sample = rownames(test_df),
                       truth = test_df$state,
                       glm_prob = predict(model_glm, test_df, type="prob")[, "case"],
                       rf_prob  = predict(model_rf,  test_df, type="prob")[, "case"],
                       svm_prob = predict(model_svm, test_df, type="prob")[, "case"],
                       glm_pred = predict(model_glm, test_df),
                       rf_pred  = predict(model_rf,  test_df),
                       svm_pred = predict(model_svm, test_df)
)
write.csv(test_out, "d:/统计/analysis/CKD-RCC-data/model_test_predictions.csv", row.names = FALSE)

#### 3.GSE53757验证模型 ----
# 3.1 加载数据
load('/统计/analysis/CKD-RCC-data/GSE53757.Rdata')
# 提取数据
expr <- as.matrix(expr_data)    # 先转为矩阵以保证数值操作一致
expr <- log2(expr + 1)
gene_data <- expr[c('C3', 'NNMT', 'CYP27B1'), ]
pd_data <- pd[, c('tissue:ch1')]
gene_data <- as.data.frame(t(gene_data))
pre_data <- cbind(gene_data, pd_data)
# 更改变量值
pre_data$state <- ifelse(pre_data$pd_data == 'normal kidney', 0, 1)
pre_data <- pre_data[, c(1,2,3,5)]
# 如果需要因子标签与训练一致
pre_data$state_f <- factor(ifelse(pre_data$state==1, "case", "control"), levels=c("control","case"))

# 3.2 依照训练时的预处理对验证集 predictors 做 center/scale
predictors <- c("C3","NNMT","CYP27B1")
if (!exists("pre_data")) stop("未找到 pre_data，请先运行验证集数据准备步骤并生成 pre_data")

# 使用保存的 preProcValues 优先进行标准化
preproc_path <- '/统计/analysis/CKD-RCC-data/RCC/preProcValues.rds'
if (file.exists(preproc_path)) {
  preProcValues <- readRDS(preproc_path)
  predict_data <- predict(preProcValues, pre_data[, predictors, drop = FALSE])
} else {
  # 回退：若模型包含 preProcess，可尝试用任一模型的 preProcess
  loaded_any <- FALSE
  for (mp in c("model_glm.rds","model_rf.rds","model_svm.rds")) {
    mpath <- file.path('/统计/analysis/CKD-RCC-data/RCC/', mp)
    if (file.exists(mpath)) {
      mtmp <- readRDS(mpath)
      if (!is.null(mtmp$preProcess) && inherits(mtmp$preProcess, "preProcess")) {
        predict_data <- predict(mtmp$preProcess, pre_data[, predictors, drop = FALSE])
        loaded_any <- TRUE
        break
      }
    }
  }
  if (!loaded_any) {
    warning("未找到预处理对象，使用验证集自身进行 center/scale（结果可能不可比）。")
    predict_data <- as.data.frame(scale(pre_data[, predictors, drop = FALSE]))
    colnames(predict_data) <- predictors
  }
}

rownames(predict_data) <- rownames(pre_data)

# 3.3 批量加载每个模型并评估
library(pROC); library(caret)

model_files <- c("model_glm.rds","model_rf.rds","model_svm.rds")
eval_list <- list()
predictions_all <- list()

for (mf in model_files) {
  mpath <- file.path('/统计/analysis/CKD-RCC-data/RCC/', mf)
  if (!file.exists(mpath)) {
    message("跳过, 未找到模型文件: ", mpath)
    next
  }
  model <- readRDS(mpath)
  model_name <- gsub("\\.rds$", "", mf)
  # 预测概率（若不支持 prob，则回退为类别）
  prob_case <- tryCatch({
    predict(model, newdata = predict_data, type = "prob")[, "case"]
  }, error = function(e){
    pred_cl <- predict(model, newdata = predict_data)
    return(ifelse(pred_cl == "case", 1, 0))
  })
  pred_class <- predict(model, newdata = predict_data)
  truth <- factor(ifelse(pre_data$state==1, "case", "control"), levels = c("control","case"))
  auc_val <- NA
  rocobj <- NULL
  if (!is.null(prob_case)) {
    rocobj <- tryCatch(roc(response = truth, predictor = prob_case, levels = c("control","case")), error = function(e) NULL)
    if (!is.null(rocobj)) auc_val <- as.numeric(auc(rocobj))
  }
  cm <- confusionMatrix(pred_class, truth, positive = "case")
  eval_list[[model_name]] <- list(auc = auc_val, cm = cm, roc = rocobj)
  # 保存单模型预测结果
  pred_df <- data.frame(sample = rownames(predict_data),
                        truth = truth,
                        prob_case = ifelse(is.null(prob_case), NA, prob_case),
                        pred = pred_class,
                        model = model_name,
                        stringsAsFactors = FALSE)
  out_csv <- file.path('/统计/analysis/CKD-RCC-data/RCC/', paste0("predictions_", model_name, ".csv"))
  write.csv(pred_df, out_csv, row.names = FALSE)
  predictions_all[[model_name]] <- pred_df
  message("模型 ", model_name, " 验证完成：AUC=", ifelse(is.na(auc_val), "NA", round(auc_val,3)))
}

# 3.4 汇总并保存比较表
summary_df <- do.call(rbind, lapply(names(eval_list), function(nm){
  aucv <- eval_list[[nm]]$auc
  accv <- as.numeric(eval_list[[nm]]$cm$overall["Accuracy"])
  sensv <- as.numeric(eval_list[[nm]]$cm$byClass["Sensitivity"])
  specv <- as.numeric(eval_list[[nm]]$cm$byClass["Specificity"])
  data.frame(model = nm, AUC = aucv, Accuracy = accv, Sensitivity = sensv, Specificity = specv, stringsAsFactors = FALSE)
}))
summary_csv <- file.path('/统计/analysis/CKD-RCC-data/RCC/', "validation_models_summary.csv")
write.csv(summary_df, summary_csv, row.names = FALSE)
message("验证汇总已保存: ", summary_csv)

# 3.5 可选：绘制并保存三条 ROC 曲线（若均有 roc 对象）
roc_plot_path <- file.path('/统计/analysis/CKD-RCC-data/RCC/', "validation_models_ROC.png")
png(roc_plot_path, width = 800, height = 800)
cols <- c("red","blue","green")
names_list <- names(eval_list)
plotted <- FALSE
i <- 1
legend_labels <- c()
for (nm in names_list) {
  rocobj <- eval_list[[nm]]$roc
  auc <- as.numeric(eval_list[[nm]][["auc"]])
  label <- paste0(nm, " (AUC=", sprintf("%.3f", auc), ")")
  legend_labels <- c(legend_labels, label)
  if (!is.null(rocobj)) {
    if (!plotted) {
      plot(rocobj, col = cols[i], main = "RCC Validation ROC curves")
      plotted <- TRUE
    } else {
      plot(rocobj, col = cols[i], add = TRUE)
    }
  } else {
    if (!plotted) {
      plot(0,0,type="n", xlab="", ylab="", main="Validation ROC curves")
      plotted <- TRUE
    }
  }
  i <- i + 1
}
if (length(legend_labels) > 0) {
  legend("bottomright", legend = legend_labels, col = cols[1:length(legend_labels)], lwd = 2)
}
dev.off()
message("若存在 ROC 对象, 已保存 ROC 图: ", roc_plot_path)

#### 4. 加载数据集GSE104954 -----
# 4.1 加载数据
load('./GSE104954_1.RData')
load('./GSE104954_2.RData')
# 4.2 提取数据
gene1 <- expr_matrix_genes[c('C3', 'CYP27B1', 'NNMT'), ]
gene2 <- expr_matrix_genes_2[c('C3', 'CYP27B1', 'NNMT'), ]
gene_data <- cbind(gene1, gene2)
gene_data <- as.data.frame(t(gene_data))
pd1 <- pd[, c('geo_accession', 'diagnosis:ch1')]
pd2 <- pd_2[, c('geo_accession', 'diagnosis:ch1')]
pd_data <- rbind(pd1, pd2)
# 4.3 合并
pre_data <- cbind(gene_data, pd_data)
# 4.4更改变量值
pre_data$state <- ifelse(is.na(pre_data$`diagnosis:ch1`), 0, 1)
pre_data <- pre_data[, c(1,2,3,6)]

#### 5. 构建模型 -----
# 训练并比较 Logistic / Random Forest / SVM 模型
set.seed(123)

# 载入包（如无则提示安装）
library(caret); library(pROC); library(randomForest); library(kernlab)

# 准备数据（假设 pre_data 已存在，列为 C3, NNMT, CYP27B1, age, sex, state）
# 转换状态为因子，保证阳性类别命名为 "case"
pre_data$state_f <- factor(ifelse(pre_data$state==1, "case", "control"), levels=c("control","case"))

# 去除含 NA 的样本（如有）
pre_data <- na.omit(pre_data)

# 选择预测变量
predictors <- c("C3","NNMT","CYP27B1")

# 划分训练/测试集（70/30）
trainIndex <- createDataPartition(pre_data$state_f, p = 0.7, list = FALSE)
train <- pre_data[trainIndex, ]
test  <- pre_data[-trainIndex, ]

# 预处理：中心化与标准化基于训练集
preProcValues <- preProcess(train[, predictors], method = c("center","scale"))
train_pp <- predict(preProcValues, train[, predictors])
test_pp  <- predict(preProcValues, test[, predictors])

# 将处理后的预测变量与因变量合并
train_df <- data.frame(train_pp, state = train$state_f)
test_df  <- data.frame(test_pp,  state = test$state_f)

# 训练控制：5折交叉验证，重复3次，输出 ROC
ctrl <- trainControl(method = "repeatedcv",
                     number = 5,
                     repeats = 3,
                     classProbs = TRUE,
                     summaryFunction = twoClassSummary,
                     savePredictions = "final")

# 1) Logistic regression
set.seed(123)
model_glm <- train(state ~ ., data = train_df,
                   method = "glm",
                   family = binomial,
                   metric = "ROC",
                   trControl = ctrl)

# 2) Random Forest
set.seed(123)
model_rf <- train(state ~ ., data = train_df,
                  method = "rf",
                  metric = "ROC",
                  trControl = ctrl,
                  tuneLength = 5)

# 3) SVM (radial)
set.seed(123)
model_svm <- train(state ~ ., data = train_df,
                   method = "svmRadial",
                   metric = "ROC",
                   trControl = ctrl,
                   tuneLength = 5)

# 在测试集上评估：概率、预测、AUC、混淆矩阵
eval_model <- function(model, test_df){
  prob <- predict(model, newdata = test_df, type = "prob")[, "case"]
  pred <- predict(model, newdata = test_df)
  rocobj <- roc(response = test_df$state, predictor = prob, levels = c("control","case"))
  auc_val <- auc(rocobj)
  cm <- confusionMatrix(pred, test_df$state, positive = "case")
  list(model = model, auc = as.numeric(auc_val), roc = rocobj, cm = cm)
}

res_glm <- eval_model(model_glm, test_df)
res_rf  <- eval_model(model_rf, test_df)
res_svm <- eval_model(model_svm, test_df)

# 输出结果简表
results_summary <- data.frame(
  model = c("Logistic", "RandomForest", "SVM"),
  AUC = c(res_glm$auc, res_rf$auc, res_svm$auc),
  Accuracy = c(res_glm$cm$overall["Accuracy"], res_rf$cm$overall["Accuracy"], res_svm$cm$overall["Accuracy"])
)
print(results_summary)

# 打印混淆矩阵与 AUC 详细信息
print("Logistic - Confusion Matrix:")
print(res_glm$cm)
print(paste("AUC:", round(res_glm$auc,3)))

print("RandomForest - Confusion Matrix:")
print(res_rf$cm)
print(paste("AUC:", round(res_rf$auc,3)))

print("SVM - Confusion Matrix:")
print(res_svm$cm)
print(paste("AUC:", round(res_svm$auc,3)))

# 比较交叉验证结果（resamples）
model_list <- list(Logistic = model_glm, RF = model_rf, SVM = model_svm)
resamps <- resamples(model_list)
summary(resamps)
# 可视化：dotplot(resamps)
# 保存所有模型
save_dir <- "d:/统计/analysis/CKD-RCC-data/CKD/"
if (!dir.exists(save_dir)) dir.create(save_dir, recursive = TRUE)

saveRDS(model_glm, file = file.path(save_dir, "model_glm.rds"))
saveRDS(model_rf,  file = file.path(save_dir, "model_rf.rds"))
saveRDS(model_svm, file = file.path(save_dir, "model_svm.rds"))
# 若存在单独的 preProcValues（训练时外部做的 center/scale），也保存
if (exists("preProcValues")) saveRDS(preProcValues, file = file.path(save_dir, "preProcValues.rds"))
message("已保存 models: model_glm.rds, model_rf.rds, model_svm.rds (和 preProcValues.rds 如存在)")

# 导出测试集预测结果
test_out <- data.frame(sample = rownames(test_df),
                       truth = test_df$state,
                       glm_prob = predict(model_glm, test_df, type="prob")[, "case"],
                       rf_prob  = predict(model_rf,  test_df, type="prob")[, "case"],
                       svm_prob = predict(model_svm, test_df, type="prob")[, "case"],
                       glm_pred = predict(model_glm, test_df),
                       rf_pred  = predict(model_rf,  test_df),
                       svm_pred = predict(model_svm, test_df)
)
write.csv(test_out, "d:/统计/analysis/CKD-RCC-data/CKD/model_test_predictions.csv", row.names = FALSE)

#### 6. GSE104948验证模型 -----
# 6.1 加载数据
load('./GSE104948_1.RData')
load('./GSE104948_2.RData')
# 提取数据
gene1 <- expr_matrix_genes[c('C3', 'CYP27B1', 'NNMT'), ]
gene2 <- expr_matrix_genes_2[c('C3', 'CYP27B1', 'NNMT'), ]
gene_data <- cbind(gene1, gene2)
gene_data <- as.data.frame(t(gene_data))
pd1 <- pd[, c('geo_accession', 'diagnosis:ch1')]
pd2 <- pd_2[, c('geo_accession', 'diagnosis:ch1')]
pd_data <- rbind(pd1, pd2)
# 合并
pre_data <- cbind(gene_data, pd_data)
# 更改变量值
pre_data$state <- ifelse(is.na(pre_data$`diagnosis:ch1`), 0, 1)
pre_data <- pre_data[, c(1,2,3,6)]
# 如果需要因子标签与训练一致
pre_data$state_f <- factor(ifelse(pre_data$state==1, "case", "control"), levels=c("control","case"))

# 6.2 依照训练时的预处理对验证集 predictors 做 center/scale
predictors <- c("C3","NNMT","CYP27B1")
if (!exists("pre_data")) stop("未找到 pre_data，请先运行验证集数据准备步骤并生成 pre_data")

# 使用保存的 preProcValues 优先进行标准化
preproc_path <- './CKD/preProcValues.rds'
if (file.exists(preproc_path)) {
  preProcValues <- readRDS(preproc_path)
  predict_data <- predict(preProcValues, pre_data[, predictors, drop = FALSE])
} else {
  # 回退：若模型包含 preProcess，可尝试用任一模型的 preProcess
  loaded_any <- FALSE
  for (mp in c("model_glm.rds","model_rf.rds","model_svm.rds")) {
    mpath <- file.path('./CKD/', mp)
    if (file.exists(mpath)) {
      mtmp <- readRDS(mpath)
      if (!is.null(mtmp$preProcess) && inherits(mtmp$preProcess, "preProcess")) {
        predict_data <- predict(mtmp$preProcess, pre_data[, predictors, drop = FALSE])
        loaded_any <- TRUE
        break
      }
    }
  }
  if (!loaded_any) {
    warning("未找到预处理对象，使用验证集自身进行 center/scale（结果可能不可比）。")
    predict_data <- as.data.frame(scale(pre_data[, predictors, drop = FALSE]))
    colnames(predict_data) <- predictors
  }
}

rownames(predict_data) <- rownames(pre_data)

# 6.3 批量加载每个模型并评估
library(pROC); library(caret)

model_files <- c("model_glm.rds","model_rf.rds","model_svm.rds")
eval_list <- list()
predictions_all <- list()

for (mf in model_files) {
  mpath <- file.path('./CKD/', mf)
  if (!file.exists(mpath)) {
    message("跳过, 未找到模型文件: ", mpath)
    next
  }
  model <- readRDS(mpath)
  model_name <- gsub("\\.rds$", "", mf)
  # 预测概率（若不支持 prob，则回退为类别）
  prob_case <- tryCatch({
    predict(model, newdata = predict_data, type = "prob")[, "case"]
  }, error = function(e){
    pred_cl <- predict(model, newdata = predict_data)
    return(ifelse(pred_cl == "case", 1, 0))
  })
  pred_class <- predict(model, newdata = predict_data)
  truth <- factor(ifelse(pre_data$state==1, "case", "control"), levels = c("control","case"))
  auc_val <- NA
  rocobj <- NULL
  if (!is.null(prob_case)) {
    rocobj <- tryCatch(roc(response = truth, predictor = prob_case, levels = c("control","case")), error = function(e) NULL)
    if (!is.null(rocobj)) auc_val <- as.numeric(auc(rocobj))
  }
  cm <- confusionMatrix(pred_class, truth, positive = "case")
  eval_list[[model_name]] <- list(auc = auc_val, cm = cm, roc = rocobj)
  # 保存单模型预测结果
  pred_df <- data.frame(sample = rownames(predict_data),
                        truth = truth,
                        prob_case = ifelse(is.null(prob_case), NA, prob_case),
                        pred = pred_class,
                        model = model_name,
                        stringsAsFactors = FALSE)
  out_csv <- file.path('./CKD/', paste0("predictions_", model_name, ".csv"))
  write.csv(pred_df, out_csv, row.names = FALSE)
  predictions_all[[model_name]] <- pred_df
  message("模型 ", model_name, " 验证完成：AUC=", ifelse(is.na(auc_val), "NA", round(auc_val,3)))
}

# 6.4 汇总并保存比较表
summary_df <- do.call(rbind, lapply(names(eval_list), function(nm){
  aucv <- eval_list[[nm]]$auc
  accv <- as.numeric(eval_list[[nm]]$cm$overall["Accuracy"])
  sensv <- as.numeric(eval_list[[nm]]$cm$byClass["Sensitivity"])
  specv <- as.numeric(eval_list[[nm]]$cm$byClass["Specificity"])
  data.frame(model = nm, AUC = aucv, Accuracy = accv, Sensitivity = sensv, Specificity = specv, stringsAsFactors = FALSE)
}))
summary_csv <- file.path('./CKD/', "validation_models_summary.csv")
write.csv(summary_df, summary_csv, row.names = FALSE)
message("验证汇总已保存: ", summary_csv)

# 6.5 可选：绘制并保存三条 ROC 曲线（若均有 roc 对象）
roc_plot_path <- file.path('./CKD/', "validation_models_ROC.png")
png(roc_plot_path, width = 800, height = 800)
cols <- c("red","blue","green")
names_list <- names(eval_list)
plotted <- FALSE
i <- 1
legend_labels <- c()
for (nm in names_list) {
  rocobj <- eval_list[[nm]]$roc
  auc <- as.numeric(eval_list[[nm]][["auc"]])
  label <- paste0(nm, " (AUC=", sprintf("%.3f", auc), ")")
  legend_labels <- c(legend_labels, label)
  if (!is.null(rocobj)) {
    if (!plotted) {
      plot(rocobj, col = cols[i], main = "CKD Validation ROC curves")
      plotted <- TRUE
    } else {
      plot(rocobj, col = cols[i], add = TRUE)
    }
  } else {
    if (!plotted) {
      plot(0,0,type="n", xlab="", ylab="", main="Validation ROC curves")
      plotted <- TRUE
    }
  }
  i <- i + 1
}
if (length(legend_labels) > 0) {
  legend("bottomright", legend = legend_labels, col = cols[1:length(legend_labels)], lwd = 2)
}
dev.off()
message("若存在 ROC 对象, 已保存 ROC 图: ", roc_plot_path)

#### 7. 提取Logistic regression模型参数 -----
#### 7.1 CKD
# 加载保存的 glm 模型并提取系数（β）、SE、p 值，及 OR 与 95% CI
model_path <- "d:/统计/analysis/CKD-RCC-data/CKD/model_glm.rds"
if (!file.exists(model_path)) stop("模型文件不存在: ", model_path)
mod <- readRDS(model_path)

# 若为 caret::train 对象，取 finalModel；否则直接假定为 glm 对象
if (inherits(mod, "train") && !is.null(mod$finalModel)) {
  glm_obj <- mod$finalModel
} else if (inherits(mod, "glm")) {
  glm_obj <- mod
} else {
  stop("读取到的对象既不是 caret::train 也不是 glm 对象，请检查。")
}

# 提取系数表
coef_mat <- coef(summary(glm_obj))   # Estimate, Std. Error, z value, Pr(>|z|)
coef_df <- as.data.frame(coef_mat, stringsAsFactors = FALSE)
coef_df$term <- rownames(coef_df)

# 计算 OR 与 95% CI (基于估计值及标准误)
coef_df$OR <- exp(coef_df$Estimate)
coef_df$OR_lower <- exp(coef_df$Estimate - 1.96 * coef_df$`Std. Error`)
coef_df$OR_upper <- exp(coef_df$Estimate + 1.96 * coef_df$`Std. Error`)

# 重新排列列顺序，保留必要列
coef_df <- coef_df[, c("term", "Estimate", "Std. Error", "z value", "Pr(>|z|)", "OR", "OR_lower", "OR_upper")]

# 输出并保存
print(coef_df)
write.csv(coef_df, file = "d:/统计/analysis/CKD-RCC-data/CKD/model_glm.rdsmodel_glm_coefficients.csv", row.names = FALSE, quote = FALSE)
message("系数已保存: d:/统计/analysis/CKD-RCC-data/CKD/model_glm_coefficients.csv")

#### 7.2 RCC
model_path <- "d:/统计/analysis/CKD-RCC-data/RCC/model_glm.rds"
if (!file.exists(model_path)) stop("模型文件不存在: ", model_path)
mod <- readRDS(model_path)

# 若为 caret::train 对象，取 finalModel；否则直接假定为 glm 对象
if (inherits(mod, "train") && !is.null(mod$finalModel)) {
  glm_obj <- mod$finalModel
} else if (inherits(mod, "glm")) {
  glm_obj <- mod
} else {
  stop("读取到的对象既不是 caret::train 也不是 glm 对象，请检查。")
}
coef_tab <- as.data.frame(coef(summary(glm_obj)))
coef_tab$term <- rownames(coef_tab)
names(coef_tab)[1:2] <- c("Estimate","Std.Error")
# 计算 log 范围并检查极端值
lower_log <- coef_tab$Estimate - 1.96 * coef_tab$Std.Error
upper_log <- coef_tab$Estimate + 1.96 * coef_tab$Std.Error
coef_tab$lower_log <- lower_log
coef_tab$upper_log <- upper_log

# 报告异常项：SE 为 NA / 非有限，或上下界超出安全阈值
bad_idx <- which(is.na(coef_tab$Std.Error) | !is.finite(coef_tab$Std.Error) |
                   is.infinite(lower_log) | is.infinite(upper_log) |
                   lower_log < -700 | upper_log > 700)
if (length(bad_idx) > 0) {
  message("发现可能导致 exp() 下溢/上溢或分离的系数/SE：")
  print(coef_tab[bad_idx, c("term","Estimate","Std.Error","lower_log","upper_log")])
} else {
  message("未检测到极端 log 范围。")
}

# 更稳健地计算 OR 与 CI：使用数值上限/下限限制，避免直接得到 0/Inf
lower_log_clamped <- pmax(lower_log, -700)   # 防止 exp(-large) 下溢
upper_log_clamped <- pmin(upper_log, 700)    # 防止 exp(large) 上溢
coef_tab$OR <- exp(coef_tab$Estimate)
coef_tab$OR_lower <- exp(lower_log_clamped)
coef_tab$OR_upper <- exp(upper_log_clamped)

# 若怀疑分离或极端估计，建议用 profile CI 或 Firth 修正
# 1) profile CI（可能较慢）
prof_ok <- tryCatch({
  conf <- tryCatch(confint(glm_obj), error=function(e) NULL)
  !is.null(conf)
}, error=function(e) FALSE)
if (prof_ok) {
  conf <- confint(glm_obj)
  coef_tab$OR_lower_profile <- exp(conf[,1])
  coef_tab$OR_upper_profile <- exp(conf[,2])
}

# 保存诊断表
write.csv(coef_tab, "d:/统计/analysis/CKD-RCC-data/RCC/glm_coefficients_diagnostic.csv", row.names = FALSE)
message("诊断结果已保存：d:/统计/analysis/CKD-RCC-data/RCC/glm_coefficients_diagnostic.csv")

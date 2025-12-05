# ============================================================
# LIBRERÍAS
# ============================================================
library(readxl)
library(dplyr)
library(caret)
library(e1071)
library(ggplot2)
library(pROC)
library(reshape2)
library(gridExtra)

# ============================================================
# 1. CARGA DE DATOS
# ============================================================
data <- read_xlsx("Data diabetes con variables importantes.xlsx")

# ============================================================
# 2. SELECCIÓN DE VARIABLES RELEVANTES
# ============================================================
vars <- c("EDAD","SEXO","CON_DX_OBESIDAD","CON_DX_HIPERTENSION",
          "CON_DX_SALUDMENTAL","CANT_ATENCIONES",
          "CANT_ATENCIONES_HOSP","DIAS_HOSP","TIPO_DIABETES")

data <- data[, vars]

# ============================================================
# 3. CREACIÓN DE 3 CLASES CLÍNICAS
# ============================================================
data$CLASE_DIAB <- case_when(
  data$TIPO_DIABETES == "Diabetes mellitus tipo 1" ~ "Tipo1",
  data$TIPO_DIABETES == "Diabetes mellitus tipo 2" ~ "Tipo2",
  TRUE ~ "Otros"
)

data$CLASE_DIAB <- as.factor(data$CLASE_DIAB)
table(data$CLASE_DIAB) 

# ============================================================
# 4. CONVERSIÓN DE VARIABLES
# ============================================================
data <- data %>% mutate(
  SEXO = as.factor(SEXO),
  CON_DX_OBESIDAD = as.factor(CON_DX_OBESIDAD),
  CON_DX_HIPERTENSION = as.factor(CON_DX_HIPERTENSION),
  CON_DX_SALUDMENTAL = as.factor(CON_DX_SALUDMENTAL)
)

data <- as.data.frame(data)


# ============================================================
# 5. GRÁFICOS IMPORTANTES
# ============================================================

# ------------------------------------------------------------
# 5.1 Gráfico de distribución de CLASE_DIAB
# ------------------------------------------------------------

ggplot(data, aes(x = CLASE_DIAB, fill = CLASE_DIAB)) +
  geom_bar(color = "white", alpha = 0.8) +
  scale_fill_manual(values = c("Tipo1" = "#6baed6",
                               "Tipo2" = "#4292c6",
                               "Otros" = "#9ecae1")) +
  theme_minimal(base_size = 13) +
  labs(
    title = "Distribución de las 3 clases de Diabetes",
    x = "Clase de Diabetes",
    y = "Frecuencia"
  )


# -------------------------------
# 5.2 Distribuciones Cuantitativas 
# -------------------------------

num_vars <- c("EDAD","CANT_ATENCIONES","CANT_ATENCIONES_HOSP","DIAS_HOSP")

plots_num <- lapply(num_vars, function(v){
  ggplot(data, aes_string(x = v)) +
    geom_histogram(aes(y = ..density..), bins = 40,
                   fill = "#6baed6", color = "white", alpha = 0.8) +
    geom_density(color = "red", size = 1.2) +
    theme_minimal(base_size = 12) +
    labs(title = paste("Distribución de", v), x = v, y = "Densidad")
})

# Mostrar todo en una sola figura
grid.arrange(grobs = plots_num, ncol = 2,
             top = "Distribuciones de Variables Cuantitativas")


# -------------------------------
# 5.3 Distribuciones Cualitativas 
# -------------------------------

cat_vars <- c("SEXO","CON_DX_OBESIDAD","CON_DX_HIPERTENSION",
              "CON_DX_SALUDMENTAL")

plots_cat <- lapply(cat_vars, function(v){
  ggplot(data, aes_string(x = v, fill = v)) +
    geom_bar(color = "white", alpha = 0.9) +
    theme_minimal(base_size = 12) +
    theme(legend.position = "none") +
    labs(title = paste("Frecuencias de", v), x = v, y = "Conteo")
})

# Mostrar todos juntos
grid.arrange(grobs = plots_cat, ncol = 2,
             top = "Distribuciones de Variables Cualitativas")



# ============================================================
# 6. DIVISIÓN TRAIN – TEST
# ============================================================
set.seed(999)
idx <- createDataPartition(data$CLASE_DIAB, p = 0.70, list = FALSE)

train <- data[idx, ]
test  <- data[-idx, ]


# ============================================================
# 7. ENTRENAMIENTO NAIVE BAYES
# ============================================================
modelo_nb <- naiveBayes(
  CLASE_DIAB ~ EDAD + SEXO + CON_DX_OBESIDAD + CON_DX_HIPERTENSION +
    CON_DX_SALUDMENTAL + CANT_ATENCIONES + 
    CANT_ATENCIONES_HOSP + DIAS_HOSP,
  data = train,
  laplace = 2
)


# ============================================================
# 8. PREDICCIÓN
# ============================================================
pred <- predict(modelo_nb, newdata = test)
pred_prob <- predict(modelo_nb, newdata = test, type = "raw")


# ============================================================
# 9. MATRIZ DE CONFUSIÓN
# ============================================================
confusion <- confusionMatrix(pred, test$CLASE_DIAB)
print(confusion)

cm <- confusion$table
accuracy <- round(sum(diag(cm)) / sum(cm), 4)
cat("\nACCURACY FINAL:", accuracy, "\n")


# ============================================================
# 10. MATRIZ DE CONFUSIÓN VISUAL
# ============================================================
cm_df <- as.data.frame(cm)

ggplot(cm_df, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), color="white", size=5) +
  scale_fill_gradient(low = "#74add1", high = "#d73027") +
  theme_minimal() +
  labs(
    title = "Matriz de Confusión – Naive Bayes",
    x = "Clase Real",
    y = "Clase Predicha"
  )

# ============================================================
# 11. MÉTRICAS COMPLETAS POR CLASE
# ============================================================

metricas <- data.frame(
  Clase = rownames(confusion$byClass),
  Sensibilidad = round(confusion$byClass[,"Sensitivity"], 3),
  Especificidad = round(confusion$byClass[,"Specificity"], 3),
  `Valor Pred. Positivo` = round(confusion$byClass[,"Pos Pred Value"], 3),
  `Valor Pred. Negativo` = round(confusion$byClass[,"Neg Pred Value"], 3),
  `F1 Score` = round(confusion$byClass[,"F1"], 3)
)

print(metricas)

# ============================================================
# 12. TABLA DE PREDICCIONES 
# ============================================================
predicciones_df <- data.frame(
  Real = test$CLASE_DIAB,
  Predicho = pred
)

t(head(predicciones_df, 56))

# ============================================================
# 13. GRÁFICO DE MÉTRICAS DEL MODELO (ACCURACY, PRECISIÓN, RECALL, F1)
# ============================================================

# Accuracy general
df_acc <- data.frame(
  Metrica = "Accuracy",
  Valor = accuracy
)

# Promedio macro de otras métricas
df_scores <- data.frame(
  Metrica = c("Precisión (PPV)", "Recall (Sensibilidad)", "F1 Score"),
  Valor = c(
    mean(confusion$byClass[,"Pos Pred Value"], na.rm = TRUE),
    mean(confusion$byClass[,"Sensitivity"], na.rm = TRUE),
    mean(confusion$byClass[,"F1"], na.rm = TRUE)
  )
)

# Unir todo
df_metricas <- rbind(df_acc, df_scores)

# Gráfico
ggplot(df_metricas, aes(x = Metrica, y = Valor, fill = Metrica)) +
  geom_bar(stat = "identity", color = "white", alpha = 0.9) +
  scale_fill_manual(values = c("#08519c","#3182bd","#6baed6","#9ecae1")) +
  theme_minimal(base_size = 13) +
  labs(
    title = "Métricas de Desempeño del Modelo Naive Bayes",
    x = "Métrica",
    y = "Valor"
  ) +
  geom_text(aes(label = round(Valor,3)), vjust = -0.5, size = 5)




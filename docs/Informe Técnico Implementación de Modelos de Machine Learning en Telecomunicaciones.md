# **Informe Técnico: Implementación de Modelos de Machine Learning en Telecomunicaciones**

    - Equipo de Trabajo: Felipe Huincaman, David  Ramírez Luna
    - Asignatura: Machine Learning
    - Docente: Profesora Jazna Meza Hidalgo
    - Fecha de elaboración: 17 de Noviembre, 2026

# **1. Problema de negocio**
Para las empresas de telecomunicaciones, retener clientes es un desafío enorme. En un mercado donde los usuarios necesitan conectividad a diario, es muy fácil que se vayan a la competencia por un corte, una mala experiencia o una mejor oferta. Por esto, la tasa de abandono (churn) es uno de los mayores riesgos económicos del sector. Si consideramos que conseguir un cliente nuevo cuesta hasta cinco veces más que mantener a uno actual, no controlar la fuga se convierte en una pérdida directa de ingresos que golpea las ganancias de la empresa.

Para reducir este problema, es necesario identificar a los clientes en riesgo de abandono y comprender sus características. Desde el análisis de datos, el proyecto busca responder tres preguntas: ¿Cómo se agrupan los clientes según sus hábitos de consumo y facturación?, ¿Qué clientes presentan características asociadas al abandono? y ¿Qué tan bien se puede estimar su antigüedad a partir de los servicios contratados y las características de su cuenta?

Al entender los distintos perfiles mediante la segmentación, predecir con precisión quiénes se van a ir y estimar los ingresos que podría recuperar al retenerlos, la empresa puede gastar mejor su presupuesto. Esto le permite al equipo comercial enfocarse en los usuarios que generan más valor, armar campañas a la medida de cada grupo y mejorar el servicio antes de que aparezcan reclamos, haciendo que retener clientes sea la base para que la empresa siga creciendo.

# **2. Objetivos del proyecto**
## **Objetivo general del proyecto:**
Crear una estrategia basada en datos para reducir la pérdida de dinero por el abandono de clientes en la empresa de telecomunicaciones. Esto se apoya en agrupar a los usuarios según cómo se comportan y consumen, detectar a tiempo quiénes van a cancelar, y estimar su antiguedad en la compañía. El fin de esto es armar campañas de fidelización a la medida y gastar mejor el presupuesto del equipo de retención.

## **Objetivos específicos de etapa de Implementación de Modelos de Machine Learning:**
1. Comprensión de la base de clientes: Analizar el historial y las características de los usuarios para encontrar los factores y motivos reales que provocan la cancelación del servicio, entregando datos confiables para tomar decisiones.
2. Segmentación del mercado: Identificar y definir perfiles de clientes que consumen y pagan de forma similar, para que el equipo de marketing pueda armar campañas de fidelización pensadas y adaptadas para cada grupo.
3. Detección de fugas: Identificar con anticipación a los clientes que tienen una alta probabilidad de abandonar la compañía, entregando alertas tempranas para poder actuar antes de que el usuario cierre su cuenta.
4. Estimación de la antigüedad y proyección de ingresos: Estimar la antigüedad de los clientes y calcular, por separado, los ingresos que podría conservar la empresa al evitar abandonos, considerando los resultados de clasificación y los supuestos financieros definidos.
5. Validación de la solución: Asegurar que los modelos predictivos sean precisos y confiables, garantizando que las estrategias comerciales y la inversión en retención se basen en cálculos reales que reduzcan los gastos por falsas alarmas o fugas que no vimos venir.
6. Responsabilidad ética: Revisar el impacto comercial y social del proyecto, asegurando que se respete la privacidad de los clientes, que sus datos se usen de forma transparente y que no haya sesgos ni discriminación al armar las campañas de fidelización.

# **3. Definición de KPIs que resolverán el problema de negocio**
Para asegurar que los modelos de Machine Learning generen resultados medibles en la empresa, el desempeño del proyecto se evaluará utilizando los siguientes Indicadores Clave de Desempeño (KPIs):

## **Tasa de Retención Predictiva**
Se divide el número de clientes que siguen con el servicio a los tres meses por el número de clientes que recibieron la oferta, y se multiplica por 100. Los clientes que reciben la oferta se eligen entre los que el modelo marca como en riesgo. La aceptación de la oferta se registra por separado.

Para saber cuántos clientes siguieron con el servicio gracias a la oferta, se repartiría al azar a los clientes marcados como en riesgo en dos grupos. Un grupo recibiría la oferta y el otro seguiría con la atención habitual. A los tres meses se compararía el porcentaje de clientes que siguió con el servicio en cada grupo.

## **Proyección de Ingresos Recuperados**
Estima cuánto podría seguir cobrando la empresa gracias a los abandonos que logre evitar. Para cada abandono detectado, se multiplica la cuota mensual por los meses de facturación que se espera conservar y por la proporción de abandonos que se espera evitar. Luego se suman esos valores. El ejemplo de la sección 7.1.3 usa tres meses de facturación después de la oferta.

## **Retorno de Inversión (ROI) de la Retención**
Compara los ingresos recuperados con el costo de contactar a los clientes señalados y ofrecer incentivos.
- Se resta el costo total de la campaña a los ingresos recuperados y se divide la diferencia por el costo total. El resultado se expresa como porcentaje.
- Los falsos positivos aumentan la cantidad de contactos y pueden generar gasto en descuentos para clientes que habrían seguido con el servicio de todos modos.

## **Índice de Fuga por Clúster**
Mide qué porcentaje de clientes abandonó el servicio en cada grupo. Se divide el número de abandonos de un grupo por el total de clientes de ese grupo y se multiplica por 100. La sección 8.1.4 compara esos porcentajes.

# **4. Metodología utilizada (CRISP-DM)**
Para estructurar y ejecutar este proyecto se adoptó la metodología CRISP-DM, asegurando un desarrollo ordenado y enfocado en resolver el problema del negocio.

1. Comprensión del Negocio: Se evaluó el impacto financiero del abandono de clientes en la empresa. Para abordarlo, se definieron objetivos analíticos de clasificación, regresión y segmentación, cuyo éxito se medirá utilizando los KPIs de retención y rentabilidad definidos previamente.
2. Comprensión de los Datos: Se cargó un dataset de 7043 registros y 21 variables. La exploración inicial mostró un desbalance en la variable objetivo, con una tasa de abandono del 26,5%. Además, se observó que los clientes que abandonan tienen una permanencia media de 17,98 meses frente a los 37,57 meses de los usuarios activos, y pagan cargos mensuales más altos.
3. Preparación de los Datos: El proceso de limpieza y transformación en Python incluyó:
    - Seudonimización: Se aplicó SHA-256 a los identificadores de los clientes y se almacenaron los valores resultantes en customerID_Hash, reemplazando los identificadores originales en el conjunto procesado.
    - Tratamiento de Nulos: Se imputaron con cero los 11 valores nulos detectados en los cargos totales, ya que correspondían a clientes nuevos con cero meses de antiguedad.
    - Revisión de Calidad: Se verificó que no existían registros duplicados ni valores atípicos extremos en las variables numéricas utilizando el método del Rango Intercuartil (IQR). 
4. Modelado: Con los datos procesados mediante pipelines de Scikit-Learn, el desarrollo se dividió en tres enfoques:
    - Clasificación: Modelos supervisados para predecir la probabilidad de que un cliente abandone el servicio.
    - Regresión: Algoritmos supervisados para estimar la antigüedad registrada de los clientes, expresada en meses, utilizando sus características, servicios contratados e información de facturación.
    - Segmentación (Clustering): Algoritmos no supervisados para agrupar clientes con comportamientos similares y detectar anomalías.
5. Evaluación: El desempeño de los modelos se evaluó primero mediante métricas matemáticas (como Exactitud, Precisión y Recall). Luego, esos resultados se conectaron con los KPIs de negocio para medir su utilidad real para la empresa. 
6. Despliegue: La solución se entrega mediante un repositorio que reúne el código fuente, los datos, el notebook, las dependencias, los resultados y la documentación técnica.

    Para su aplicación en la empresa, se propone utilizar el modelo de clasificación para identificar clientes en riesgo de abandono y complementar sus predicciones con los perfiles obtenidos mediante la segmentación.

    Los resultados permitirían orientar las campañas de retención y evaluar su efectividad mediante los KPIs definidos. La implementación en producción, la automatización de las predicciones y el seguimiento del desempeño quedan fuera del alcance actual del proyecto.

## **Herramientas de desarrollo y trabajo colaborativo**

Para coordinar el trabajo del equipo, controlar las modificaciones y asegurar la reproducibilidad del proyecto, se utilizaron las siguientes herramientas:

- **Git — Control de versiones:** permitió registrar el historial de cambios, mantener la trazabilidad de las modificaciones e integrar las contribuciones de los integrantes durante las distintas etapas del desarrollo.

- **GitHub — Repositorio colaborativo:** centralizó el código fuente, el conjunto de datos, la documentación técnica y los resultados del modelado. Su historial de commits permite identificar las contribuciones individuales y consultar la evolución del proyecto.

- **Jupyter Notebook — Entorno de desarrollo:** integró el código Python, el análisis exploratorio, las visualizaciones y los resultados de los modelos en un documento ejecutable, facilitando la revisión técnica y la reproducción de los experimentos.

- **Matriz RACI — Distribución de responsabilidades:** estableció las funciones de cada integrante en las etapas de CRISP-DM, definiendo quién ejecuta, aprueba, asesora y recibe información sobre las actividades del proyecto.

**Repositorio del proyecto:** [Telco Customer Churn – Machine Learning](https://github.com/david-ramirezl/telco_customer-Modelos-de-Machine-Learning).

# **5. Descripción General y Calidad del Conjunto de Datos**
## **Fuente de datos y estructura** 
El conjunto de datos se carga desde un archivo CSV alojado en GitHub:

https://raw.githubusercontent.com/david-ramirezl/data/refs/heads/main/Telco_Customer_Churn_Dataset.csv

Durante la carga inicial se identificaron 7043 registros y 21 columnas. En la revisión de los tipos de datos se observó que `TotalCharges` estaba almacenada como texto, a pesar de contener valores numéricos, por lo que se convirtió a tipo numérico. También se transformó `SeniorCitizen`, originalmente representada mediante 0 y 1, en una variable categórica con los valores `No` y `Sí`. Las demás columnas de texto se convirtieron al tipo `object` para facilitar su posterior tratamiento.

La información se agrupa en cuatro categorías principales:

- **Variable de abandono:** Indica si el cliente se dio de baja o canceló su servicio durante el último mes. Está representada en la variable objetivo Churn.
- **Servicios suscritos:** Detalla los productos contratados por cada cliente. Esto incluye servicio telefónico, múltiples líneas, tipo de internet, seguridad en línea, respaldo en la nube, protección de dispositivos, soporte técnico y streaming de TV y películas.
- **Información de la cuenta:** Atributos sobre el contrato y el historial de facturación del cliente, tales como la cantidad de meses que lleva en la compañía (tenure), el tipo de contrato, el método de pago, el uso de facturación electrónica, los cargos mensuales y los cargos totales acumulados.
- Información demográfica: Características del perfil del cliente. Incluye su género, un indicador de si es adulto mayor (SeniorCitizen), y su situación familiar para saber si convive con pareja o tiene dependientes.

# **6. Preparación y análisis exploratorio de los datos (EDA)**
Antes de entrenar los modelos, se revisó y exploró la base de datos para asegurar su calidad y entender cómo se comportan los clientes.

## **6.1 Revisión y calidad de los datos**
La revisión de los 7043 registros permitió identificar los siguientes aspectos relacionados con la calidad de los datos:

- **Seudonimización:** Se aplicó la función hash SHA-256 al identificador de cada cliente, almacenando el resultado en `customerID_Hash` y evitando conservar el identificador original en el conjunto procesado.
- **Completitud e imputación:** Se detectaron 11 valores nulos en `TotalCharges`. Todos correspondían a registros con `tenure = 0`, por lo que se reemplazaron por cero.
- **Valores atípicos:** Mediante el método del Rango Intercuartil (IQR), no se detectaron valores atípicos en `tenure`, `MonthlyCharges` y `TotalCharges`.
- **Duplicidad:** No se encontraron filas completamente duplicadas en el conjunto de datos.  

## **6.2 Análisis Descriptivo y Comportamiento del Cliente**

El análisis exploratorio permitió identificar características de los clientes y diferencias entre quienes permanecen en la compañía y quienes abandonan el servicio.

### **Perfil Demográfico y Distribución de Servicios**

La distribución por género es equilibrada, con 3555 hombres (50,5%) y 3488 mujeres (49,5%). El 83,8% de los clientes no pertenece a la categoría de adultos mayores. Además, el 90,3% tiene contratado servicio telefónico y el 55% mantiene contratos mensuales.

En cuanto al abandono, se registraron 5174 clientes que permanecen en la compañía (73,5%) y 1869 que abandonaron el servicio (26,5%).

### **Distribución de las Variables Numéricas**

Las variables numéricas presentan las siguientes estadísticas:

| Variable | Media | Mediana | Desviación estándar | Mínimo | Máximo |
|---|---:|---:|---:|---:|---:|
| `tenure` | 32,37 | 29,00 | 24,56 | 0,00 | 72,00 |
| `MonthlyCharges` | 64,76 | 70,35 | 30,09 | 18,25 | 118,75 |
| `TotalCharges` | 2283,30 | 1397,48 | 2266,77 | 18,80 | 8684,80 |

La antigüedad presenta una distribución con concentraciones de clientes nuevos y clientes con una permanencia prolongada. Los cargos totales muestran una asimetría positiva, con una mayor concentración de valores bajos y una cola hacia montos más altos.

### **Ciclo de Vida y Costos según el Abandono**

Al comparar los promedios de las variables numéricas según la variable `Churn`, se observan las siguientes diferencias:

| Variable | Clientes activos | Clientes que abandonaron |
|---|---:|---:|
| Antigüedad (`tenure`) | 37,57 meses | 17,98 meses |
| Cargos mensuales (`MonthlyCharges`) | $61,27 | $74,44 |
| Cargos totales (`TotalCharges`) | $2555,34 | $1531,80 |

Los clientes que abandonaron el servicio presentan una antigüedad promedio menor y cargos mensuales superiores. En cambio, quienes permanecen acumulan un mayor monto de facturación total, lo que se relaciona con su mayor tiempo de permanencia.

En el análisis de correlación de Pearson también se identificó una relación positiva entre `tenure` y `TotalCharges` (0,826). Respecto al abandono, se obtuvo una correlación negativa con `tenure` (-0,352), mientras que `MonthlyCharges` presentó una relación positiva (0,193) y `TotalCharges` una relación negativa (-0,199).

### **Factores Asociados al Abandono**

El análisis de las variables categóricas permitió identificar diferencias en las tasas de abandono entre distintos grupos de clientes:

- **Características personales:** No se observaron diferencias importantes entre hombres y mujeres. En cambio, los adultos mayores presentan una tasa de abandono del 41,7%, frente al 23,6% de quienes no pertenecen a esta categoría. También se observaron mayores tasas de abandono entre clientes sin pareja y sin dependientes.
- **Tipo de conexión:** Los clientes con fibra óptica presentan una tasa de abandono del 41,9%, mientras que en quienes utilizan DSL es del 19,0%. Los clientes sin servicio de Internet registran un 7,4%.
- **Seguridad y soporte:** Los clientes que no tienen contratados servicios de seguridad en línea o soporte técnico presentan tasas de abandono cercanas al 41,7%. Entre quienes sí los contratan, las tasas se encuentran aproximadamente entre 14,6% y 15,2%. El respaldo en línea y la protección de dispositivos también muestran diferencias favorables a los clientes que tienen estos servicios.
- **Tipo de contrato:** Los contratos mensuales presentan un 42,7% de abandono, frente al 11,2% de los contratos anuales y el 2,8% de los contratos de dos años.
- **Facturación y pagos:** Los clientes con facturación electrónica presentan una tasa de abandono del 33,5%, frente al 16,3% de quienes utilizan facturación tradicional. El cheque electrónico registra la tasa más alta entre los métodos de pago, con un 45,2%.

Estos resultados muestran asociaciones entre determinadas características de los clientes y el abandono del servicio. Sin embargo, no permiten afirmar que una característica específica sea la causa directa de la cancelación.

# **7. Implementación de modelos de aprendizaje supervisado**

## **Criterios de selección de algoritmos**

La selección de los algoritmos consideró el objetivo de cada tarea, las características de los datos y la posibilidad de comparar métodos con distintos enfoques.

**Clasificación:** El objetivo es predecir si un cliente abandonará el servicio (`Churn`). Se seleccionaron algoritmos capaces de resolver problemas de clasificación binaria:

- **Regresión Logística:** se utilizó como referencia por su enfoque lineal y facilidad de interpretación.
- **SVM:** permite evaluar un método que separa las clases mediante una frontera de decisión.
- **Árbol de Decisión:** se incluyó por su estructura basada en reglas, que facilita la interpretación de las predicciones.
- **Random Forest:** combina varios árboles entrenados en paralelo para reducir la variabilidad de las predicciones.
- **XGBoost:** construye árboles de forma secuencial, buscando corregir los errores de los anteriores.

**Regresión:** El objetivo es estimar la antigüedad del cliente (`tenure`), una variable numérica expresada en meses. Se seleccionaron dos enfoques:

- **Regresión Lineal:** permite representar relaciones lineales entre las variables predictoras y la antigüedad.
- **Árbol de Decisión Regresor:** permite identificar relaciones no lineales mediante reglas y divisiones de los datos.

## **7.1 Clasificación**
### **7.1.1 Preparación para el modelado**
#### **Criterios de selección de características**
La selección de las variables predictoras consideró su relación estadística con la variable objetivo. Para las variables categóricas se utilizó el coeficiente V de Cramér, que permite medir la fuerza de asociación entre dos variables. Los resultados se utilizaron como referencia para identificar las características con asociaciones más marcadas con el abandono, sin asumir una relación de causalidad.

<p align="center">
  <img src="../resultados/clasificacion/plots/vcramer.png" alt="Correlación: V Cramer vs. Churn" width="600"/>
  <br>
  <em>Mapa de Calor de Correlación: V Cramer vs. Churn</em>
</p>

Para las variables numéricas se utilizó la correlación de Pearson. La relación positiva más alta se observó entre `tenure` y `TotalCharges`, con un coeficiente de 0,826. También se identificó una relación negativa entre `tenure` y `Churn` (-0,352), y una relación positiva entre `MonthlyCharges` y `Churn` (0,193). Estos resultados describen asociaciones lineales entre las variables, pero no permiten establecer relaciones de causa y efecto.

<p align="center">
  <img src="../resultados/clasificacion/plots/corr_pearson.png" alt="Matriz de Correlación" width="600"/>
  <br>
  <em>Matriz de Correlación</em>
</p>

La limpieza final de los datos no se hizo solo con cortes estadísticos estrictos; al revisar los gráficos, decidimos dejar variables como la facturación electrónica (PaperlessBilling), ya que mostraban tendencias muy claras sobre la fuga de clientes, a pesar de que su correlación matemática fuera más baja.

#### **Ingeniería de características**
Para representar mejor el comportamiento del usuario, creamos un transformador personalizado (TelcoFeatureEngineer) que se integra directamente al flujo del modelo. Este código de Python generó cinco variables nuevas:

- Total_Servicios_Extra: Suma de hasta seis servicios adicionales contratados, para medir qué tan "comprometido" está el cliente a la empresa.
- Pago_Automatico: Variable binaria que indica si el cliente usa pago automático, lo que ayuda a evaluar si hay trabas o problemas en el cobro mensual.
- Vive_Solo: Medida de apoyo familiar generada al revisar si el cliente no tiene pareja ni dependientes.
- Aumento_Tarifa: Diferencia calculada entre el cargo mensual actual y el promedio histórico que ha pagado el usuario.
- Perfil_Alto_Riesgo: Variable binaria que marca a los clientes que tienen contrato mes a mes y además usan fibra óptica.

Al mismo tiempo, este paso descartó columnas que no aportaban valor (como el género o el servicio telefónico) y eliminó las variables originales que ya estaban resumidas en las nuevas, dejando el dataset más limpio.

#### **Partición del conjunto de datos**
La variable objetivo Churn se pasó a formato binario (1 y 0) para que los modelos la puedan procesar sin problemas. Luego, los datos se dividieron dejando un 80% para entrenar y un 20% para probar. Aquí aplicamos un muestreo estratificado (stratify=y) para asegurar que la tasa de abandono real del dataset (26.5%) se mantuviera igual en ambos grupos, evitando que el modelo aprenda de forma desbalanceada, y fijamos una semilla aleatoria (random_state=42) para poder replicar los resultados exactos en el futuro.

#### **Pipelines de transformación**
Para preparar los datos se utilizaron `ColumnTransformer` y `Pipeline`, aplicando transformaciones según el tipo de variable. Las variables categóricas nominales se codificaron mediante One-Hot Encoding, mientras que las binarias se representaron numéricamente con valores 0 y 1. Para la variable ordinal `Contract`, se conservó el orden de sus categorías: mensual, un año y dos años.

Estas transformaciones se integraron en pipelines específicos para cada modelo, evitando realizar el preprocesamiento de forma global antes de la separación entre entrenamiento y prueba.

### **7.1.2 Entrenamiento de modelos**
Se probaron tres modelos iniciales con los mismos clientes de prueba. La matriz de confusión cruza lo que predijo cada modelo con lo que ocurrió. Un verdadero positivo es un abandono detectado. Un falso positivo es un aviso de abandono para un cliente que siguió con el servicio. Un falso negativo es un abandono que pasó inadvertido.

La **exactitud** indica qué parte de todas las predicciones fue correcta. El **recall** indica qué parte de los abandonos se detectó y la **precisión** indica qué parte de los avisos de abandono fue correcta. El **F1** resume precisión y recall en un solo valor. El **ROC-AUC** mide qué tan bien distingue el modelo a los clientes que abandonan de los que permanecen, al considerar distintos puntos de corte.

#### **Modelo de Regresión Logística**
- **Transformaciones específicas:** Se utilizó un pipeline numérico con imputación por la media (`SimpleImputer`) y escalamiento mediante `MinMaxScaler`. No se incorporó Winsorizer, ya que el análisis previo no detectó valores atípicos según el criterio IQR.
- **Configuración del modelo:** Se utilizó `LogisticRegression` con ponderación balanceada de clases (`class_weight='balanced'`) y semilla aleatoria 42.
- En el conjunto de prueba obtuvo una exactitud de 72,0 %, una precisión de 0,484, un recall de 0,791 y un F1 de 0,600 para la clase de abandono.

<p align="center">
  <img src="../resultados/clasificacion/plots/cm_lr.png" alt="Matriz de Confusión - Regresión Logística" width="600"/>
  <br>
  <em>Matriz de Confusión - Regresión Logística</em>
</p>

La matriz de confusión muestra que el modelo identificó correctamente 296 abandonos (Verdaderos Positivos), mientras que 78 clientes que abandonaron no fueron detectados (Falsos Negativos). También clasificó incorrectamente a 316 clientes que permanecieron en la compañía como posibles abandonos (Falsos Positivos).

La curva ROC obtuvo un AUC de 0,830, lo que indica una buena capacidad para distinguir entre clientes que abandonan y clientes que permanecen en la compañía.

<p align="center">
  <img src="../resultados/clasificacion/plots/rocauc_lr.png" alt="Curva ROC - Regresión Logística" width="600"/>
  <br>
  <em>Curva ROC - Regresión Logística</em>
</p>

#### **Modelo de Máquinas de Vectores de Soporte (SVM)**
- **Transformaciones específicas:** Se utilizó `MinMaxScaler` para ajustar la escala de las variables numéricas, ya que SVM es sensible a las diferencias de magnitud entre ellas.
- **Configuración del modelo:** Se utilizó `SVC` con kernel radial (`rbf`) y clases balanceadas. Para obtener probabilidades se incorporó `CalibratedClassifierCV`, utilizando calibración sigmoide y validación cruzada de cinco particiones (`cv=5`, `ensemble=False`).
- En el conjunto de prueba obtuvo una exactitud de 76,2 %, una precisión de 0,539, un recall de 0,703 y un F1 de 0,610 para la clase de abandono.

<p align="center">
  <img src="../resultados/clasificacion/plots/cm_svm.png" alt="Matriz de confusión de SVM" width="600"/>
  <br>
  <em>Matriz de Confusión - SVM</em>
</p>

La matriz de confusión muestra que SVM identificó correctamente 263 clientes que abandonaron, pero dejó sin detectar 111 casos. También registró 225 Falsos Positivos. Aunque obtuvo la mayor Exactitud y Precisión entre los modelos iniciales, su Recall de 0,703 fue el más bajo, por lo que identificó una menor proporción de los abandonos reales.

El ROC-AUC obtenido fue de 0,814, el valor más bajo entre los tres modelos iniciales. Esto indica una menor capacidad de discriminación frente a Regresión Logística y Árbol de Decisión.

<p align="center">
  <img src="../resultados/clasificacion/plots/rocauc_svm.png" alt="Curva ROC de SVM" width="600"/>
  <br>
  <em>Curva ROC - SVM</em>
</p>

#### **Modelo de Árbol de Decisión (DecisionTreeClassifier)**
- Transformaciones específicas: A diferencia de los otros modelos, para el árbol de decisión armamos un pipeline numérico aparte que solo rellena los valores faltantes (SimpleImputer). No hicimos escalamiento ni tratamos los valores atípicos, porque los modelos de árboles dividen los datos usando reglas lógicas y no les afecta la escala de las variables.
- Configuración del modelo: Usamos DecisionTreeClassifier limitando su profundidad a 5 niveles (max_depth=5). Esta regla es clave para que el modelo no se sobreajuste (que no memorice los datos de entrenamiento). Además mantuvimos el peso balanceado para las clases.
- Métricas de rendimiento: El árbol logró una Exactitud general del 71.3%. Al predecir las fugas, tuvo la Precisión más baja (0.476), pero destacó consiguiendo el Recall más alto de todos los modelos (0.824), con un F1-Score de 0.603. Sus gráficos y el AUC están aquí:

<p align="center">
  <img src="../resultados/clasificacion/plots/cm_dtc.png" alt="Matriz de Confusión - Árbol de Decisión" width="600"/>
  <br>
  <em>Matriz de Confusión - Árbol de Decisión</em>
</p>

Revisando la matriz de confusión, el Árbol de Decisión detectó correctamente 308 fugas (Verdaderos Positivos), y bajó los Falsos Negativos a solo 66 casos. El lado negativo de ser tan sensible es que subieron los Falsos Positivos, llegando a 339 predicciones erróneas de fuga.

La curva ROC confirma esto con un AUC de 0.827, mostrando que clasifica bastante bien y compite de cerca con los otros modelos que probamos.

<p align="center">
  <img src="../resultados/clasificacion/plots/rocauc_dtc.png" alt="Curva ROC del Árbol de Decisión" width="600"/>
  <br>
  <em>Curva ROC - Árbol de Decisión</em>
</p>

### **7.1.3 Modelos de ensamble y optimización de hiperparámetros**
Para mejorar la clasificación, se incorporaron dos modelos de ensamble: Random Forest y XGBoost. Ambos combinan árboles de decisión, pero usan estrategias distintas. Random Forest aplica *Bagging*, entrenando varios árboles y combinando sus predicciones. XGBoost utiliza *Boosting*, construyendo árboles de forma secuencial para corregir errores anteriores.

Primero se evaluaron ambos modelos con una configuración base y luego se buscaron mejores valores para sus hiperparámetros. También se optimizó el Árbol de Decisión para mantener un modelo individual de referencia.

#### **Evaluación inicial de los modelos de ensamble**
Los modelos base se configuraron con los siguientes parámetros:

| Modelo | Configuración inicial |
|---|---|
| Random Forest | 100 árboles, profundidad máxima de 5 niveles y ponderación balanceada de clases. |
| XGBoost | 100 estimadores, profundidad máxima de 5 niveles, tasa de aprendizaje de 0,1 y ponderación de clases de 2,768. |

#### **Acerca de los rangos de hiperparámetros**

Los rangos evaluados permiten comparar distintos niveles de complejidad, capacidad predictiva y costo computacional.

- **Número de estimadores:** se evaluaron entre 100 y 500 árboles para analizar si aumentar su cantidad mejora la estabilidad de las predicciones.
- **Profundidad máxima:** se probaron árboles de distintas profundidades para controlar su complejidad y evaluar el riesgo de sobreajuste.
- **Cantidad mínima de muestras:** se ajustaron los requisitos para dividir nodos y formar hojas, limitando la creación de reglas demasiado específicas.
- **Tasa de aprendizaje:** en XGBoost se evaluaron valores entre 0,01 y 0,1 para controlar la contribución de cada nuevo árbol.
- **Submuestreo:** se probaron proporciones entre 0,7 y 1,0 para evaluar el efecto de utilizar diferentes cantidades de registros y características durante el entrenamiento de XGBoost.
- **Ponderación de clases:** se evaluaron distintas configuraciones para determinar su efecto sobre la detección de abandonos y las falsas alarmas.

RandomizedSearchCV permitió explorar un espacio de búsqueda más amplio con una cantidad limitada de iteraciones, mientras que GridSearchCV evaluó exhaustivamente un conjunto más acotado de combinaciones.

Ambos utilizaron las mismas particiones de entrenamiento y prueba que los modelos individuales, junto con sus respectivos pipelines de ingeniería de características y preprocesamiento.

**Resultados iniciales en el conjunto de prueba:**

| Modelo | Exactitud | Precisión | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest base | 75,2% | 0,522 | 0,786 | 0,628 | 0,838 |
| XGBoost base | 75,0% | 0,520 | 0,775 | 0,622 | 0,836 |

Los resultados iniciales fueron similares. Random Forest obtuvo valores ligeramente superiores y se utilizó como referencia para medir los cambios tras la optimización.

#### **Metodología de optimización de hiperparámetros**

Se utilizaron dos métodos de búsqueda de Scikit-Learn:

- **RandomizedSearchCV:** prueba una cantidad definida de combinaciones elegidas al azar dentro del espacio de búsqueda, sin evaluar todas las posibilidades.
- **GridSearchCV:** evalúa todas las combinaciones incluidas en una cuadrícula de parámetros.

Ambos métodos utilizaron validación cruzada estratificada de 5 particiones (`StratifiedKFold`, `cv=5`). Así se mantuvo una proporción similar de clientes que permanecen y que abandonan en cada partición.

Cada búsqueda usó el F1 de «Sí abandona» para elegir una configuración. Luego se compararon las configuraciones elegidas con los mismos datos de prueba.

<table>
<tr>
<td valign="top">

#### **Configuración de las búsquedas**

##### **Valores probados para XGBoost**

| Hiperparámetro | RandomizedSearchCV | GridSearchCV |
|---|---|---|
| `n_estimators` | 100, 200, 300, 500 | 100, 200 |
| `max_depth` | 3, 4, 5, 6 | 3, 5 |
| `learning_rate` | 0,01; 0,03; 0,05; 0,1 | 0,05; 0,1 |
| `subsample` | 0,7; 0,8; 1,0 | No incluido |
| `colsample_bytree` | 0,7; 0,8; 1,0 | No incluido |
| `scale_pos_weight` | 1,0; 1,66; 2,0; 2,76 | 1,66; 2,76 |
| Número de Iteraciones| 25 | 16 |

</td>
<td valign="top">

##### **Valores probados para Random Forest**

| Hiperparámetro | RandomizedSearchCV | GridSearchCV |
|---|---|---|
| `n_estimators` | 100, 200, 300, 500 | 100, 200 |
| `max_depth` | 5, 8, 12, None | 5, 10, None |
| `min_samples_split` | 2, 5, 10 | No incluido |
| `min_samples_leaf` | 1, 2, 4 | 1, 4 |
| `class_weight` | balanced, balanced_subsample, None | balanced, balanced_subsample |
| Número de Iteraciones | 20 | 24 |

</td>
</tr>
</table>

También se optimizó el Árbol de Decisión. Se evaluaron su profundidad máxima, el mínimo de registros para dividir un nodo, el tamaño mínimo de las hojas y el criterio de división.

#### **Resultados de la optimización de XGBoost**

Se compararon las configuraciones de RandomizedSearchCV y GridSearchCV, tanto en validación cruzada como en el conjunto de prueba.

| Método | Mejor F1 en CV | F1 Test | Recall Test | Precisión Test | ROC-AUC Test |
|---|---:|---:|---:|---:|---:|
| RandomizedSearchCV | 0,6326 | **0,6357** | 0,7513 | **0,5510** | **0,8398** |
| GridSearchCV | 0,6297 | 0,6208 | **0,8075** | 0,5042 | 0,8381 |

Los mejores hiperparámetros encontrados fueron:

<table>
<tr>
<td valign="top">

##### **RandomizedSearchCV**

| Parámetro | Valor seleccionado |
|---|---:|
| `n_estimators` | 100 |
| `max_depth` | 3 |
| `learning_rate` | 0,05 |
| `subsample` | 0,8 |
| `colsample_bytree` | 0,8 |
| `scale_pos_weight` | 2,0 |

</td>
<td valign="top">

##### **GridSearchCV**

| Parámetro | Valor seleccionado |
|---|---:|
| `n_estimators` | 100 |
| `max_depth` | 3 |
| `learning_rate` | 0,05 |
| `scale_pos_weight` | 2,76 |

</td>
</tr>
</table>

RandomizedSearchCV obtuvo el mayor F1-Score, Precisión y ROC-AUC. GridSearchCV logró el Recall más alto (0,8075), por lo que identificó una mayor proporción de los clientes que abandonaron el servicio.

**Evaluación de las matrices de confusión**

La siguiente matriz corresponde a XGBoost optimizado mediante GridSearchCV:

<table>
<tr>
<td valign="top">

| Valores reales / Predicciones | No abandona | Sí abandona |
|---|---:|---:|
| No abandona | 738 | 297 |
| Sí abandona | 72 | 302 |

</td>
<td valign="top">

![*Figura: Matriz de confusión de XGBoost optimizado con GridSearchCV.*](../resultados/clasificacion/plots/cm_xgbopt_gridcv.png)

</td>
</tr>
</table>

El modelo identificó 302 de los 374 clientes que abandonaron y no detectó 72, lo que corresponde a un Recall de 80,75%. Además, clasificó erróneamente como posibles abandonos a 297 clientes que permanecieron.

En comparación, la configuración de RandomizedSearchCV obtuvo la siguiente matriz:

<table>
<tr>
<td valign="top">

| Valores reales / Predicciones | No abandona | Sí abandona |
|---|---:|---:|
| No abandona | 806 | 229 |
| Sí abandona | 93 | 281 |

</td>
<td valign="top">

![*Figura: Matriz de confusión de XGBoost optimizado con RandomizedSearchCV.*](../resultados/clasificacion/plots/cm_xgbt_randomcv.png)

</td>
</tr>
</table>

Esta configuración detectó 281 abandonos y omitió 93. Su Recall fue menor (75,13%), pero registró menos falsas alarmas que GridSearchCV (229 frente a 297), por lo que obtuvo una Precisión mayor.

**Evaluación de las curvas ROC**

| Método | ROC-AUC |
|---|---:|
| RandomizedSearchCV | 0,8398 |
| GridSearchCV | 0,8381 |
| XGBoost base | 0,8360 |

**Curvas ROC de XGBoost optimizado mediante RandomizedSearchCV y GridSearchCV**

<p align="center">
  <img src="../resultados/clasificacion/plots/roc_xbgopt_randomcv.png" alt="Curva ROC de XGBoost con RandomizedSearchCV" width="309" />
  <img src="../resultados/clasificacion/plots/roc_xgbopt_gridcv.png" alt="Curva ROC de XGBoost con GridSearchCV" width="300" />
</p>

Los valores de ROC-AUC son similares. RandomizedSearchCV obtuvo el resultado más alto, aunque la diferencia es pequeña. Por tanto, ambas configuraciones tienen una capacidad de discriminación parecida, pese a sus diferencias en Precisión y Recall.

#### **Resultados de la optimización de Random Forest**

En Random Forest también se compararon ambos métodos de búsqueda.

| Método | Mejor F1 en CV | F1 Test | Recall Test | Precisión Test | ROC-AUC Test |
|---|---:|---:|---:|---:|---:|
| RandomizedSearchCV | 0,6296 | **0,6334** | **0,7807** | 0,5328 | **0,8394** |
| GridSearchCV | **0,6313** | 0,6323 | 0,7540 | **0,5444** | 0,8365 |

RandomizedSearchCV obtuvo valores ligeramente superiores de F1-Score, Recall y ROC-AUC en prueba. GridSearchCV logró una Precisión mayor, pero identificó una proporción menor de abandonos.

Los mejores hiperparámetros encontrados por cada método de búsqueda se presentan a continuación:

| Hiperparámetro | RandomizedSearchCV | GridSearchCV |
|---|---:|---:|
| `n_estimators` | 500 | 200 |
| `max_depth` | 8 | `None` |
| `min_samples_split` | 2 | 2 (default)|
| `min_samples_leaf` | 1 | 4 |
| `class_weight` | `balanced` | `balanced` |

RandomizedSearchCV seleccionó una configuración con mayor cantidad de árboles y una profundidad máxima de 8 niveles. GridSearchCV, en cambio, eligió 200 árboles sin establecer un límite explícito de profundidad y con un mínimo de 4 registros por hoja. En este último método, `min_samples_split` no formó parte de la búsqueda y conservó su valor predeterminado.

**Evaluación de las matrices de confusión**

La matriz de Random Forest optimizado mediante RandomizedSearchCV fue la siguiente:

<table>
<tr>
<td valign="top">

| Valores reales / Predicciones | No abandona | Sí abandona |
|---|---:|---:|
| No abandona | 779 | 256 |
| Sí abandona | 82 | 292 |

</td>
<td valign="top">

![*Figura: Matriz de confusión de Random Forest optimizado con RandomizedSearchCV.*](../resultados/clasificacion/plots/cm_rfopt_randomcv.png)

</td>
</tr>
</table>

El modelo identificó 292 de los 374 abandonos y omitió 82, con un Recall de 78,07%. También registró 256 falsos positivos: clientes que permanecieron, pero fueron clasificados como posibles abandonos.

La configuración de GridSearchCV obtuvo los siguientes resultados:

<table>
<tr>
<td valign="top">

| Valores reales / Predicciones | No abandona | Sí abandona |
|---|---:|---:|
| No abandona | 799 | 236 |
| Sí abandona | 92 | 282 |

</td>
<td valign="top">

![*Figura: Matriz de confusión de Random Forest optimizado con GridSearchCV.*](../resultados/clasificacion/plots/cm_rfopt_gridcv.png)

</td>
</tr>
</table>

Esta configuración detectó 282 abandonos y omitió 92. Su Recall fue menor que el de RandomizedSearchCV (75,40%), pero redujo los falsos positivos a 236 y alcanzó una Precisión de 0,5444.

**Evaluación de las curvas ROC**

| Método | ROC-AUC |
|---|---:|
| RandomizedSearchCV | 0,8394 |
| GridSearchCV | 0,8365 |
| Random Forest base | 0,838 |

**Curvas ROC de Random Forest optimizado mediante RandomizedSearchCV y GridSearchCV.**

<p align="center">
  <img src="../resultados/clasificacion/plots/roc_rfopt_randomcv.png" alt="Curva ROC de Random Forest con RandomizedSearchCV" width="325" />
  <img src="../resultados/clasificacion/plots/roc_rfopt_gridcv.png" alt="Curva ROC de Random Forest con GridSearchCV" width="300" />
</p>

RandomizedSearchCV obtuvo el mayor ROC-AUC, aunque la diferencia es pequeña y no muestra una mejora importante frente al modelo base.

#### **Optimización del Árbol de Decisión como modelo de referencia**

También se optimizó el Árbol de Decisión para conservar una referencia individual.

Las dos búsquedas eligieron configuraciones distintas y obtuvieron las mismas métricas en el conjunto de prueba.

<table>
<tr>
<td valign="top">

##### **Resultados del Árbol de Decisión**

| Método | Mejor F1 en CV | F1 Test | Recall Test | Precisión Test | ROC-AUC Test |
|---|---:|---:|---:|---:|---:|
| RandomizedSearchCV | 0,6194 | 0,6208 | 0,7834 | 0,5140 | 0,8162 |
| GridSearchCV | 0,6194 | 0,6208 | 0,7834 | 0,5140 | 0,8162 |

</td>
<td valign="top">

##### **Matriz de confusión del Árbol de Decisión**

| Valores reales / Predicciones | No abandona | Sí abandona |
|---|---:|---:|
| No abandona | 758 | 277 |
| Sí abandona | 81 | 293 |

</td>
</tr>
</table>

El modelo identificó 293 de los 374 abandonos y omitió 81. Obtuvo un Recall de 78,34% y registró 277 falsos positivos. Frente al árbol inicial, mejoró la Precisión y el F1-Score, pero redujo el Recall.

#### **Evaluación de entrenamiento**

Se compararon los resultados de entrenamiento y prueba para revisar el comportamiento de los modelos optimizados.

En XGBoost, las métricas de entrenamiento y prueba fueron las siguientes:

| Configuración | Datos | Exactitud | Precisión | Recall | F1 |
|---|---|---:|---:|---:|---:|
| RandomizedSearchCV | Entrenamiento | 0,782 | 0,567 | 0,750 | 0,646 |
| RandomizedSearchCV | Prueba | 0,771 | 0,5510 | 0,7513 | 0,6357 |
| GridSearchCV | Entrenamiento | 0,752 | 0,521 | 0,823 | 0,638 |
| GridSearchCV | Prueba | 0,738 | 0,5042 | 0,8075 | 0,6208 |

En XGBoost, la precisión y el F1 bajaron en el conjunto de prueba. La diferencia de F1 fue inferior a 0,02 en las dos configuraciones.

En Random Forest, el F1 bajó de 0,693 a 0,6334 con RandomizedSearchCV y de 0,784 a 0,6323 con GridSearchCV. La diferencia fue mayor en GridSearchCV.

En el Árbol de Decisión optimizado, el F1 fue de 0,621 en entrenamiento y de 0,6208 en prueba. El recall fue de 0,789 y 0,7834, respectivamente.

#### **Comparación de modelos base y optimizados**

Para medir el efecto de la optimización, se compararon las configuraciones iniciales con las obtenidas mediante RandomizedSearchCV y GridSearchCV.

| Modelo | Configuración | F1 Test | Recall Test | Precisión Test | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Random Forest | Base | 0,628 | 0,786 | 0,522 | 0,838 |
| Random Forest | RandomizedSearchCV | 0,6334 | 0,7807 | 0,5328 | 0,8394 |
| Random Forest | GridSearchCV | 0,6323 | 0,7540 | 0,5444 | 0,8365 |
| XGBoost | Base | 0,622 | 0,775 | 0,520 | 0,8360 |
| XGBoost | RandomizedSearchCV | **0,6357** | 0,7513 | **0,5510** | **0,8398** |
| XGBoost | GridSearchCV | 0,6208 | **0,8075** | 0,5042 | 0,8381 |

En Random Forest, RandomizedSearchCV mejoró moderadamente el F1-Score, la Precisión y el ROC-AUC, pero redujo ligeramente el Recall. GridSearchCV mejoró el F1-Score y la Precisión, aunque obtuvo menor Recall y ROC-AUC que el modelo base.

En XGBoost, RandomizedSearchCV obtuvo el mayor F1-Score, Precisión y ROC-AUC, pero redujo el Recall frente al modelo base. GridSearchCV aumentó el Recall de 0,775 a 0,8075, aunque disminuyó la Precisión y el F1-Score.

La optimización no mejoró todas las métricas al mismo tiempo. Cada configuración ofrece un equilibrio distinto entre detectar abandonos y reducir falsas alarmas.

#### **Comparación global y selección del modelo para el negocio**

Finalmente, se compararon los modelos individuales, los ensambles base y sus versiones optimizadas en el conjunto de prueba. Se consideraron Recall, Precisión, F1-Score, ROC-AUC, falsos negativos y falsos positivos.

| Modelo | Configuración | F1 | Recall | Precisión | ROC-AUC | Falsos negativos | Falsos positivos |
|---|---|---:|---:|---:|---:|---:|---:|
| Árbol de Decisión | Base | 0,603 | **0,824** | 0,476 | 0,827 | **66** | 339 |
| XGBoost | GridSearchCV | 0,6208 | **0,8075** | 0,5042 | 0,8381 | 72 | 297 |
| Regresión Logística | Base | 0,600 | 0,791 | 0,484 | 0,830 | 78 | 316 |
| Random Forest | Base | 0,628 | 0,786 | 0,522 | 0,838 | 80 | 269 |
| Árbol de Decisión | Optimizado | 0,6208 | 0,7834 | 0,5140 | 0,8162 | 81 | 277 |
| Random Forest | RandomizedSearchCV | 0,6334 | 0,7807 | 0,5328 | 0,8394 | 82 | 256 |
| XGBoost | Base | 0,622 | 0,775 | 0,520 | 0,836 | 84 | 268 |
| Random Forest | GridSearchCV | 0,6323 | 0,7540 | 0,5444 | 0,8365 | 92 | 236 |
| XGBoost | RandomizedSearchCV | **0,6357** | 0,7513 | **0,5510** | **0,8398** | 93 | 229 |
| SVM | Base | 0,610 | 0,703 | 0,539 | 0,814 | 111 | **225** |

*La precisión, el recall y el F1 corresponden a los clientes que abandonan. Se muestra la mejor configuración de cada búsqueda. Las dos búsquedas del Árbol de Decisión dieron los mismos resultados.*

La comparación muestra lo siguiente:

- **Mayor detección de abandonos:** el Árbol de Decisión base conserva el Recall más alto, con 0,824 y 66 falsos negativos.
- **Mejor Recall entre las configuraciones optimizadas:** XGBoost con GridSearchCV alcanza 0,8075 y registra 72 falsos negativos.
- **Mayor equilibrio entre Precisión y Recall:** XGBoost con RandomizedSearchCV obtiene el F1-Score más alto (0,6357), además de la mayor Precisión (0,5510).
- **Menor cantidad de falsas alarmas**. SVM base registra 225 falsos positivos y un recall de 0,703. Entre los modelos optimizados, el menor número de falsos positivos corresponde a XGBoost con RandomizedSearchCV (229).
- **Mayor ROC-AUC:** XGBoost con RandomizedSearchCV alcanza 0,8398, aunque su diferencia respecto de Random Forest con RandomizedSearchCV (0,8394) es muy pequeña.

**Selección del clasificador y cálculo de los KPIs**

Para seleccionar el modelo definitivo, se propone priorizar la detección de abandonos, manteniendo un ROI estimado de al menos un 50 % bajo los supuestos del ejercicio.

Se selecciona **XGBoost con GridSearchCV** porque detectó **302 de los 374 abandonos** entre los 1.409 clientes del conjunto de prueba. Su recall de **80,75 %** fue el mayor entre los modelos optimizados y alcanzó un ROI estimado del **51,25 %**, cumpliendo con los criterios de selección propuestos.

Para evaluar el impacto económico de los modelos, se utilizaron los siguientes cálculos:

- **Contactos** = verdaderos positivos + falsos positivos.
- **Ingresos recuperados estimados** = verdaderos positivos × 20 % × 3 × 50 u. m.
- **Costo de campaña** = contactos × 10 u. m.
- **ROI estimado** = (ingresos recuperados estimados − costo de campaña) ÷ costo de campaña × 100.

Los cálculos consideran una proporción estimada de abandonos evitados del 20 %, tres meses de facturación recuperada, una cuota mensual de referencia de 50 u. m. y un costo de campaña de 10 u. m. por cliente contactado.

| Modelo | Recall | Abandonos detectados | Falsos positivos | Contactos | Ingresos recuperados (u. m.) | Costo (u. m.) | ROI estimado |
|---|---:|---:|---:|---:|---:|---:|---:|
| Árbol de Decisión base | 82,35 % | 308 | 339 | 647 | 9.240 | 6.470 | 42,81 % |
| **XGBoost con GridSearchCV** | **80,75 %** | **302** | **297** | **599** | **9.060** | **5.990** | **51,25 %** |
| XGBoost con RandomizedSearchCV | 75,13 % | 281 | 229 | 510 | 8.430 | 5.100 | 65,29 % |

El Árbol de Decisión base detecta seis abandonos adicionales respecto a XGBoost con GridSearchCV, pero genera 42 falsos positivos más y requiere 48 contactos adicionales. Esto aumenta el costo de campaña en 480 u. m. y los ingresos recuperados en 180 u. m., reduciendo el saldo económico en 300 u. m. Además, su ROI es inferior al mínimo propuesto.

Por otra parte, XGBoost con RandomizedSearchCV obtiene el mayor ROI entre las tres configuraciones comparadas, pero identifica 21 abandonos menos que GridSearchCV.

Por estas razones, XGBoost con GridSearchCV representa la alternativa que mejor cumple con los criterios propuestos, priorizando la detección de clientes en riesgo sin dejar de considerar la rentabilidad de las campañas de retención.

Con el modelo seleccionado, el supuesto del 20 % equivale a unos **60 abandonos evitados** de los 302 detectados. Para medir la **Tasa de Retención Predictiva** será necesario observar cuántos clientes que recibieron la oferta siguen con el servicio a los tres meses. La comparación con el segundo grupo, descrita en la sección 3, permitirá estimar cuántos permanecieron gracias a la oferta.

## **7.2 Modelo de Regresión**
### **7.2.1 Preparación para el modelado**
#### **Criterios de selección de variables para el modelo**
Se seleccionó `tenure` como variable objetivo, ya que representa la antigüedad registrada de cada cliente en la compañía, expresada en meses. El modelo busca estimar este valor utilizando otras características del cliente, sus servicios contratados y su información de facturación.

Se utilizó la correlación de Pearson como referencia para analizar la relación entre las variables y `tenure`. Sin embargo, la selección final también consideró el tipo de variable y su utilidad para el modelo. Se definieron las siguientes características predictoras:

| Tipo de variable	| Características seleccionadas |
|---|---:|
| Numérica	| MonthlyCharges |
| Binarias	| Partner, Dependents |
| Nominales	| InternetService, PaymentMethod, TechSupport, StreamingTV, StreamingMovies, DeviceProtection, OnlineSecurity, OnlineBackup |
| Ordinal	| Contract |

Se excluyeron `customerID_Hash` y `Churn`, mientras que `tenure` se mantuvo como variable objetivo. `TotalCharges` no se incorporó al preprocesador, debido a su fuerte relación con la antigüedad y al riesgo de entregar al modelo información que permitiera estimarla de manera poco útil para el objetivo planteado.

#### **Partición de los datos**
Los datos se dividieron en un 80% para entrenamiento (5634 registros) y un 20% para prueba (1409 registros). Se utilizó `random_state=42` para mantener la reproducibilidad. No se aplicó muestreo estratificado, ya que se trata de una tarea de regresión con una variable objetivo numérica.

#### **Pipelines de limpieza y transformación**
Se construyeron pipelines específicos para cada modelo. Ambos aplican imputación por la media a las variables numéricas y por el valor más frecuente a las categóricas. Las variables nominales se codifican con One-Hot Encoding, mientras que las binarias y ordinales utilizan OrdinalEncoder, respetando el orden definido para `Contract`.

La diferencia está en el escalamiento: la Regresión Lineal utiliza `MinMaxScaler` en la variable numérica, mientras que el Árbol de Decisión no lo necesita. Además, se configuró `remainder='drop'` para utilizar únicamente las variables seleccionadas.

### **7.2.2 Entrenamiento de modelos**
#### **Regresión Lineal**
Se utilizó Regresión Lineal (`LinearRegression`) como método de referencia para estimar `tenure`. Este modelo permite representar relaciones lineales entre las variables predictoras y la antigüedad del cliente.

<p align="center">
  <img src="../resultados/regresion/plots/regresion_lineal_tenure.png" alt="Antigüedad observada y estimada por la Regresión Lineal" width="600"/>
  <br>
  <em>Modelo de regresión lineal de los valores reales vs predichos por la antigüedad del cliente</em>
</p>

El gráfico compara los valores reales de `tenure` con las predicciones del modelo. Los puntos más cercanos a la línea de identidad (y = x) representan estimaciones más próximas a los valores observados.


##### **Resultados de Regresión Lineal**
En el conjunto de prueba, la diferencia absoluta promedio entre la antigüedad estimada y la observada (MAE) fue de 11,93 meses. El R² de 0,6454 indica que el modelo explica alrededor del 64,5 % de la variación de la antigüedad en esos datos.

#### **Árbol de decisión para regresión**
Se implementó `DecisionTreeRegressor` para estimar la antigüedad mediante reglas de decisión. Se estableció una profundidad máxima de 5 niveles (`max_depth=5`) y una semilla aleatoria de 42 para mantener la reproducibilidad. A diferencia de la Regresión Lineal, este modelo no requiere escalamiento numérico.

<p align="center">
  <img src="../resultados/regresion/plots/arbol_decision_reg.png" alt="Árbol de Decisión para Regresión" width="800"/>
  <br>
  <em>Estructura del Árbol de Decisión para estimar la antigüedad del cliente</em>
</p>

##### **Resultados del Árbol Regresor**
En el conjunto de prueba, el Árbol de Decisión obtuvo un R² de 0,6198 y un MAE de 12,31 meses. Su resultado fue ligeramente inferior al de la Regresión Lineal en ambas métricas.

### **7.2.3 Optimización de hiperparámetros y comparación**

Se probaron distintas configuraciones con `RandomizedSearchCV` y `GridSearchCV`. Para compararlas se usó validación cruzada en cinco partes y el RMSE, un error medido en meses que da más peso a las diferencias grandes.

En Regresión Lineal se evaluó el parámetro `fit_intercept`, probando las opciones `True` y `False`. Para el Árbol de Decisión se evaluaron la profundidad máxima, el número mínimo de muestras para dividir un nodo, el tamaño mínimo de las hojas y el criterio de división.

En el caso del Árbol de Decisión se probaron 20 configuraciones mediante RandomizedSearchCV y 32 combinaciones mediante GridSearchCV.

**Resultados en el conjunto de prueba:**

| Modelo | Método | Mejor RMSE CV | RMSE Test | MAE Test | R² Test |
|---|---|---:|---:|---:|---:|
| Regresión Lineal | RandomizedSearchCV | 15,2939 | 14,9414 | **11,9307** | **0,6454** |
| Regresión Lineal | GridSearchCV | 15,2939 | 14,9414 | **11,9307** | **0,6454** |
| Decision Tree Regressor | RandomizedSearchCV | 15,7770 | **15,2520** | **12,1390** | **0,6305** |
| Decision Tree Regressor | GridSearchCV | 15,8251 | 15,4721 | 12,3125 | 0,6198 |

Los dos métodos de búsqueda obtuvieron resultados idénticos para Regresión Lineal. En el Árbol de Decisión, RandomizedSearchCV consiguió mejores resultados que GridSearchCV, con un R² más alto y menores errores.

**Comparación entre entrenamiento y prueba:**

| Modelo | Método | R² Train | MAE Train |
|---|---|---:|---:|
| Regresión Lineal | Ambos métodos | 0,6112 | 12,0305 |
| Decision Tree Regressor | RandomizedSearchCV | 0,6315 | 11,6049 |
| Decision Tree Regressor | GridSearchCV | 0,6110 | 11,9984 |

Las métricas de entrenamiento y prueba presentan diferencias relativamente pequeñas. En estos resultados no se observa una brecha amplia que indique un sobreajuste marcado.

En conjunto, la Regresión Lineal obtuvo los mejores resultados numéricos, con menor RMSE y MAE y un mayor R². La optimización del Árbol de Decisión mediante RandomizedSearchCV permitió mejorar ligeramente sus resultados iniciales, aunque no superó al modelo lineal.

### **7.2.4 Selección del modelo de regresión**

Se selecciona **Regresión Lineal** para estimar la antigüedad del cliente. En el conjunto de prueba, la diferencia absoluta promedio entre lo estimado y lo observado (MAE) fue de **11,9307 meses**, frente a **12,1390 meses** del mejor Árbol Regresor. La Regresión Lineal también explicó una mayor parte de la variación de la antigüedad, con un **R² de 0,6454**, frente a **0,6305** del árbol.

La variable `tenure` mide los meses que el cliente ya lleva en la empresa. Para calcular los ingresos recuperados, el ejemplo usa tres meses de facturación futura. Para estimar esa duración con una regresión se necesitarían datos de cuánto tiempo permanecen los clientes después de recibir la oferta.

# **8. Implementación de Modelos de Aprendizaje No Supervisado**
## **8.1 Segmentación**

El objetivo es agrupar clientes según sus características y patrones de consumo. Se utilizó K-Means para formar los grupos, la inercia y el coeficiente Silhouette para elegir cuántos grupos formar, y PCA para visualizarlos en dos dimensiones. Después se comparó cuánto abandono hubo en cada grupo.

### **8.1.1 Preparación para el modelado**
#### **Selección de variables segmentadoras**

Para realizar la segmentación se seleccionaron 13 características relacionadas con la antigüedad, facturación, servicios contratados y situación contractual de los clientes. Se excluyeron el identificador del cliente y la variable `Churn`, para evitar que los grupos se formaran directamente según la condición de abandono.

| Tipo de variable | Características seleccionadas                                                                           |
| ---------------- | ------------------------------------------------------------------------------------------------------- |
| Numéricas        | `tenure`, `MonthlyCharges`, `TotalCharges`                                                              |
| Binarias         | `Partner`, `Dependents`, `PaperlessBilling`                                                             |
| Nominales        | `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `PaymentMethod` |
| Ordinal          | `Contract`                                                                                              |

#### **Pipelines de transformación**

Se aplicaron transformaciones según el tipo de variable: imputación por la media y escalamiento MinMax para las numéricas; codificación ordinal para las binarias y el contrato; y One-Hot Encoding para las nominales.

Como resultado, se obtuvo una matriz de 7.043 registros y 26 columnas numéricas, con valores escalados al rango de 0 a 1.

### **8.1.2 Modelo K-Means**

Se utilizó K-Means para agrupar a los clientes según la similitud de sus características. Para determinar la cantidad de grupos se evaluaron valores de K entre 1 y 10 mediante el método del codo, y entre 2 y 10 mediante el coeficiente Silhouette.

El método del codo sugirió utilizar **3 clústeres**, mientras que Silhouette obtuvo su mejor resultado con K = 2 (0,3113). Se seleccionó K = 3 utilizando el resultado del codo como criterio principal.

**Selección del número de clústeres:**

<p align="center"> 
  <img src="../resultados/segmentacion/plots/K optimo e inercia.png" alt="Método del codo para seleccionar K" width="600"/>
  <br>
  <em>Figura: Selección de K mediante el método del codo</em>
</p>

<p align="center">
  <img src="../resultados/segmentacion/plots/Silhouette score.png" alt="Evaluación del número de clústeres mediante Silhouette" width="600"/>
  <br>
  <em>Figura: Evaluación de K mediante Silhouette</em>
</p>

**Resultados del modelo definitivo:**

| Indicador               | Resultado |
| ----------------------- | --------: |
| Número de clústeres (K) |         3 |
| Inercia                 | 21.367,16 |
| Silhouette Score        |    0,2598 |

El Silhouette Score de 0,2598 indica una separación limitada entre los grupos, con cierto solapamiento entre sus registros. Por lo tanto, los segmentos permiten identificar perfiles diferenciados, aunque no presentan una separación claramente definida.

### **8.1.3 Reducción de dimensionalidad con PCA**

Se utilizó PCA para representar los 26 atributos transformados en dos dimensiones y facilitar la visualización de los clústeres. Los dos componentes explican conjuntamente el **45,8 % de la variabilidad total**.

- Componente principal 1: 29,2 %.
- Componente principal 2: 16,5 %.

<p align="center">
  <img src="../resultados/segmentacion/plots/Clusters visualizados con PCA 2.png" alt="Clusters visualizados mediante PCA" width="600"/>
  <br>
  <em>Figura: Visualización de los clústeres mediante PCA</em>
</p>

La proyección muestra un grupo relativamente separado, mientras que los otros dos presentan un solapamiento visible. Esta representación permite observar parte de la estructura de los datos, aunque no refleja toda la información utilizada por K-Means, que trabajó con las 26 columnas transformadas.

### **8.1.4 Aplicación al problema de negocio**

#### **Abandono por clúster**

Para calcular el **Índice de Fuga por Clúster** de la sección 3, se dividió el número de abandonos por el total de clientes de cada grupo. La tabla muestra el resultado en porcentajes.

| Clúster | Clientes que permanecen | Clientes que abandonan |
| ------- | ----------------------: | ---------------------: |
| 0       |                  88,6 % |                 11,4 % |
| 1       |                  52,9 % |             **47,1 %** |
| 2       |                  92,6 % |                  7,4 % |

<p align="center">
  <img src="../resultados/segmentacion/plots/porcentaje de abandono por cluster.png" alt="Porcentaje de abandono por clúster" width="600"/>
  <br>
  <em>Figura: Proporción de abandono por clúster</em>
</p>

El clúster 1 presenta la mayor tasa de abandono, con un 47,1 %. En cambio, los clústeres 0 y 2 muestran tasas considerablemente menores, de 11,4 % y 7,4 %, respectivamente.

#### **Perfil de los segmentos**

Para caracterizar los grupos se calcularon los promedios de las variables numéricas y las categorías más frecuentes de las variables categóricas.

| Indicador            | Clúster 0 |  Clúster 1 | Clúster 2 |
| -------------------- | --------: | ---------: | --------: |
| Antigüedad (meses)   |     50,19 |      19,98 |     30,55 |
| Cargos mensuales ($) |     80,79 |      73,90 |     21,08 |
| Cargos totales ($)   |  4.227,14 |   1.609,78 |    662,60 |
| Tasa de abandono     |    11,4 % | **47,1 %** |     7,4 % |

Las categorías predominantes permiten complementar estos resultados:

- **Clúster 0:** predominan clientes con pareja, contrato de dos años, conexión DSL, servicios adicionales contratados y pago mediante transferencia automática.
- **Clúster 1:** predominan clientes sin pareja ni dependientes, con contrato mensual, fibra óptica, sin servicios adicionales de seguridad o soporte y pago mediante cheque electrónico.
- **Clúster 2:** predominan clientes sin pareja ni dependientes, sin servicio de Internet, con contrato de dos años y pago mediante cheque enviado por correo.

**Arquetipos y recomendaciones para el negocio**

- **Clúster 0 – Cliente consolidado y multiservicio:** presenta la mayor antigüedad y facturación acumulada, junto con una baja tasa de abandono. Se recomienda mantener su satisfacción mediante beneficios de fidelización y ofertas acordes con sus servicios contratados.
- **Clúster 1 – Cliente de fibra óptica con alto riesgo de abandono:** registra la menor antigüedad entre los grupos y una tasa de abandono de 47,1 %. Se propone priorizarlo en las campañas de retención, evaluando ofertas de contratos más largos, servicios de soporte y seguridad, e incentivos para adoptar métodos de pago automático.
- **Clúster 2 – Cliente de telefonía básica y bajo gasto:** presenta los cargos mensuales más bajos y la menor tasa de abandono. Se recomienda mantener la calidad del servicio y evitar campañas costosas que no respondan a sus necesidades.

Los resultados permiten identificar perfiles con distintos niveles de abandono y características de consumo. En particular, el clúster 1 representa el principal segmento de atención para las estrategias de retención. Estas asociaciones ayudan a orientar las decisiones comerciales, aunque no demuestran por sí solas las causas del abandono.

# **Matriz de responsabilidades (RACI)**
Esta herramienta de gestión de proyectos permite estructurar, clarificar y asignar los roles dentro de las distintas actividades de un proceso.

Se compone de cuatro roles principales:

- **Responsable (R - Responsible)**: Quien ejecuta y realiza la tarea.
- **Aprobador Final (A - Accountable)**: Quien aprueba formalmente el entregable y rinde cuentas del resultado final.
- **Consultado (C - Consulted)**: Quien aporta información clave o asesoría técnica antes de ejecutar.
- **Informado (I - Informed)**: Quien recibe actualizaciones sobre el avance o estado final de la tarea.

A continuación se presenta la asignación de roles y responsabilidades para cada fase del proyecto, siguiendo la metodología CRISP-DM:

| Tareas del Proyecto | Felipe Huincaman | David Ramírez |
| :--- | :---: | :---: |
| **Definir estructura de carpetas y crear repositorio:** | I | R |
| **Comprensión del Negocio:** Redactar la descripción del problema, objetivos y definir los KPIs estratégicos. | C | R |
| **Preparación y EDA:** Ejecutar la limpieza, transformación de datos e identificar variables relevantes. | R/A | R/A |
| **Modelado No Supervisado**: Implementar técnica para descubrir patrones o segmentos relevantes en los datos. | R/A | C |
| **Modelado Supervisado (Clasificación)**: Implementar modelos. |  R/A | R/A |
| **Modelado Ensamble (Clasificación)**: Implementar modelos. |  R/A | C |
| **Modelado Supervisado (Regresión)**: Implementar modelos. | R/A | R/A |
| **Evaluación:** Interpretar las métricas obtenidas y traducirlas a recomendaciones para el negocio. | R/A | R/A |
| **Impacto Ético**: Evaluar el impacto ético de la solución y documentarlo. | R/A | R/A |
| **Entregable 1**: Consolidar el informe técnico (.md) con la metodología CRISP-DM y hallazgos. | R | R/A |
| **Entregable 2**: Asegurar que los Notebooks .ipynb estén documentados, ordenados y sean completamente ejecutables. | R | R/C |
| **Preparación Defensa**: Elaboración de presentación y estudio cruzado de los modelos. | R/A | R/A |
| **Optimización de hiperparámetros**: Implementar algoritmos de optimización para modelos. | R/A | C |
| **Importancia de características** | R/A | C |

# **9. Limitaciones y aspectos éticos del proyecto**
## **9.1 Limitaciones**

**Falta de variables clave en los datos**:
Los puntajes bajos en las métricas (como la precisión de los clasificadores, el $R^2$ de regresión o el solapamiento en los grupos) sugieren que el conjunto de datos carece de variables críticas del negocio. No contamos con registros sobre la calidad técnica del servicio (cortes o caídas de red), historial de reclamos en atención al cliente, consumo real de datos o ofertas de la competencia, factores que influyen directamente en la decisión de irse.

**Sobreajuste al optimizar hiperparámetros**:
Los rangos de prueba se acotaron para equilibrar el tiempo de cómputo y evitar modelos excesivamente complejos. Sin embargo, al permitir que los árboles crecieran sin límite de profundidad (max_depth=None) en Random Forest (GridSearchCV), el modelo memorizó los datos de entrenamiento (F1 de 0,784 en entrenamiento frente a 0,6323 en prueba). Este sobreajuste redujo su capacidad para predecir casos nuevos y bajó su detección de abandonos frente al modelo base (que estaba limitado a 5 niveles de profundidad).

**Visión histórica de la antigüedad (tenure)**:
El modelo de regresión calcula cuántos meses lleva el cliente hasta hoy, pero no predice cuánto tiempo extra se quedará después de recibir una oferta de retención. Para proyectar ingresos futuros con exactitud, se necesita hacer seguimiento a los clientes tras aplicar las campañas.

**Fronteras difusas entre grupos**:
El Silhouette Score de 0,2598 y el 45,8 % de información explicada en el gráfico PCA muestran que los grupos se superponen parcialmente. Esto es normal en datos de consumo humano, ya que distintos perfiles comparten servicios base (como la fibra óptica) y sus hábitos cambian de forma gradual.

**Supuestos financieros fijos**:
El cálculo del ROI supone que la campaña evita el 20 % de los abandonos detectados, conserva tres meses de facturación por cada cliente retenido y considera una cuota mensual de referencia de 50 u. m. y un costo promedio de 10 u. m. por contacto. Estos valores son supuestos del proyecto y deberán validarse mediante campañas reales, considerando las diferencias de consumo y respuesta entre los clientes.

## **9.2 Aspectos éticos**

**Mitigación del sesgo por desbalance en la variable objetivo**: 
Dado que los clientes que abandonan representan solo el 26,5 % de los datos frente al 73,5 % que permanece, existía el riesgo de que los algoritmos ignoraran a la clase minoritaria para favorecer la exactitud global. Este riesgo estadístico se redujo aplicando muestreo estratificado en la partición de datos (stratify=y) y ajustando los pesos de las clases durante el entrenamiento (class_weight='balanced' y scale_pos_weight en XGBoost), asegurando que el modelo detecte equitativamente a los usuarios en riesgo sin subestimar su comportamiento.

**Protección de la privacidad:**
Los identificadores originales fueron reemplazados mediante la función hash SHA-256 como medida de seudonimización. Además, se excluyeron los identificadores del proceso de modelado. Estas medidas reducen la exposición de los identificadores originales, aunque no garantizan la anonimización completa de los datos.

**Prevención de discriminación:**
El análisis exploratorio identificó diferencias en las tasas de abandono según la edad. Para reducir el riesgo de discriminación directa, se excluyeron las variables SeniorCitizen y gender del modelo de clasificación. Sin embargo, otras características podrían estar relacionadas indirectamente con estos atributos, por lo que su exclusión no garantiza la ausencia de sesgos.

**Uso positivo de las alertas:**
Las predicciones del modelo deben usarse únicamente para ofrecer beneficios, mejoras de servicio o soporte preventivo. De este modo, si el modelo comete un error y marca a un cliente que no pensaba irse (Falso Positivo), este solo recibirá una mejor atención y nunca una penalización o restricción en su servicio.

**Equidad en las campañas de fidelización:**

Concentrar los descuentos exclusivamente en clientes con riesgo de abandono podría generar un trato desfavorable hacia quienes mantienen una relación estable con la empresa. Por ello, las campañas de retención deben complementarse con beneficios que reconozcan la antigüedad y fidelidad de los clientes, independientemente de su probabilidad de abandono.

**Limitaciones de la evaluación ética:**
Antes de utilizar el modelo en una campaña real, se recomienda comparar su desempeño entre distintos grupos demográficos, revisar las diferencias en las tasas de error y establecer controles de acceso a los datos de los clientes.

# **10. Conclusiones**

La aplicación de modelos supervisados y no supervisados permitió identificar patrones asociados al abandono, estimar la antigüedad de los clientes y definir perfiles comerciales. Estos resultados proporcionan evidencia para orientar las estrategias de retención y estimar su posible impacto económico.

- **Clasificación y Rentabilidad**: El modelo XGBoost optimizado (GridSearchCV) fue la mejor opción para el negocio. Detectó al 80,75 % de los clientes en riesgo (302 de 374 abandonos) y mantuvo controladas las falsas alarmas (297 casos). Esto permite ejecutar campañas de retención con un ROI estimado del 51,25 %, superando al Árbol de Decisión base (42,81 %) al evitar gastos innecesarios en contactos equivocados.

- **Regresión y Permanencia**: La Regresión Lineal superó al Árbol de Decisión al estimar la antigüedad de los clientes (tenure), logrando un margen de error promedio (MAE) de 11,93 meses y explicando el 64,54 % de la variación de los datos ($R^2$). Esto entrega una base clara para calcular la permanencia histórica según los servicios contratados.

- **Segmentación de Clientes**: El modelo K-Means ($K=3$) dividió la cartera en tres perfiles claros sin mirar previamente quién abandonó. El Clúster 1 (clientes con fibra óptica, contrato mensual, pago con cheque electrónico y sin servicios de soporte ni seguridad) concentró una tasa de abandono del 47,1 %, muy por encima del 11,4 % y 7,4 % de los otros dos grupos.

# **11. Recomendaciones para el negocio**

- **Priorizar al Clúster 1**: Enfocar el presupuesto de retención en los clientes que XGBoost marque en riesgo y que pertenezcan al Clúster 1, ya que tienen la mayor probabilidad de fuga y pagan cargos mensuales altos ($73,90 en promedio).

- **Fidelización mediante servicios adicionales:** Evaluar campañas que incentiven la contratación de planes anuales, servicios de soporte técnico, seguridad en línea y métodos de pago automático. Estas características presentan menores tasas de abandono en el análisis exploratorio, aunque su efecto sobre la retención deberá comprobarse mediante pruebas A/B.

- **Ahorrar presupuesto en clientes estables**: No enviar ofertas costosas de retención al Clúster 2 (telefonía básica, gasto bajo de $21,08 y solo 7,4 % de abandono), limitándose a mantener la calidad del servicio actual.

- **Validar con pruebas A/B**: Aplicar el experimento propuesto en los KPIs (comparar un grupo que recibe la oferta frente a otro que no la recibe) durante tres meses para medir la Tasa de Retención Predictiva real y ajustar los cálculos financieros.

- **Seguimiento del modelo:** Evaluar periódicamente el desempeño del clasificador con nuevos datos, revisar los cambios en el comportamiento de los clientes y determinar cuándo es necesario volver a entrenar el modelo.

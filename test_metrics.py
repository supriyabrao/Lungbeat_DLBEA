from utils.metrics import *

y_true = [

    0,0,0,

    1,1,1,

    2,2,2

]

y_pred = [

    0,0,1,

    1,2,1,

    2,2,2

]

metrics = compute_metrics(
    y_true,
    y_pred
)

print()

print(metrics)

print()

cm = get_confusion_matrix(
    y_true,
    y_pred
)

print(cm)

print()

sen,spe = sensitivity_specificity(cm)

print("Sensitivity :",sen)

print("Specificity :",spe)

print()

report = get_classification_report(

    y_true,

    y_pred,

    ["Healthy","Asthma","COPD"]

)

print(report.keys())
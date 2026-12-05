from utils.helpers import *

results = create_results_folder()

metrics = {

    "Accuracy":0.875,

    "Precision":0.876,

    "Recall":0.875,

    "F1":0.8755,

    "Balanced Accuracy":0.85,

    "MCC":0.79,

    "Cohen Kappa":0.78

}

save_metrics(

    metrics,

    results/"metrics.txt"

)

save_summary(

    metrics,

    results/"evaluation_summary.txt"

)

save_predictions(

    [0,1,2,2],

    [0,1,1,2],

    [

        "Healthy",

        "Asthma",

        "COPD"

    ],

    results/"predictions.csv"

)

print()

print("Helpers Working Successfully")
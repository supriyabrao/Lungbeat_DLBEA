from utils.plots import *

plot_training_history(
    "results/training_history.csv"
)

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

plot_confusion(

    y_true,

    y_pred,

    [

        "Healthy",

        "Asthma",

        "COPD"

    ]

)

plot_normalized_confusion(

    y_true,

    y_pred,

    [

        "Healthy",

        "Asthma",

        "COPD"

    ]

)

print()

print("Plots Created Successfully")
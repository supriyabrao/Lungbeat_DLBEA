from dlbea.build_logmel_dataset import DatasetBuilder

builder = DatasetBuilder()

manifest = builder.build(

    input_dir=r"datasets/arce_cycles/COPD",

    output_dir=r"datasets/logmel/COPD",

    label="COPD"

)

print()
print(manifest.head())
import onnx
from onnx.external_data_helper import load_external_data_for_model, convert_model_from_external_data

def merge_onnx_data():
    model_path = "assets/amharic_model.onnx"
    output_path = "assets/amharic_model_fixed.onnx"

    print(f"--- Loading model: {model_path} ---")
    # 1. Load the model skeleton
    model = onnx.load(model_path, load_external_data=False)

    # 2. Point to the folder where the .data file lives
    # base_dir is "." because we are looking in the same folder as the .onnx
    load_external_data_for_model(model, base_dir="assets/")

    # 3. Convert all external weights to internal (embedded) weights
    convert_model_from_external_data(model)

    # 4. Save the new standalone file
    onnx.save_model(model, output_path)

    print(f"--- SUCCESS! Standalone model saved to: {output_path} ---")
    print("You can now delete the .data file if you want.")

if __name__ == "__main__":
    merge_onnx_data()
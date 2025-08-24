import gradio as gr
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


diamond_data = pd.read_csv('./data/diamonds.csv',index_col=0)
diamond_data['size'] = diamond_data['x'] * diamond_data['y'] * diamond_data['z']
#  data  preprocessing
diamond_data['cut'] = diamond_data['cut'].map({
    'Ideal':1,
    'Premium':2,
    'Good':3,
    'Very Good':4,
    'Fair':5
})
diamond_data['color'] = diamond_data['color'].map({
    'J':1,
    'I':2,
    'H':3,
    'G':4,
    'F':5,
    'E':6,
    'D':7
})
X = np.array(diamond_data[['carat','cut','size']])
y = np.array(diamond_data['price'])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
rf_regressor = RandomForestRegressor()
rf_regressor.fit(X_train, y_train)
# Mapping of cut categories to numerical values
cut_mapping = {
    'Ideal': 1.0,
    'Premium': 2.0,
    'Good': 3.0,
    'Very Good': 4.0,
    'Fair': 5.0
    }

def predict_price_model(d_carat, d_cut, d_size):
    try:
        print(f"Input values - Carat: {d_carat}, Cut: {d_cut}, Size: {d_size}")
        
        # Check input types and values
        if not all(isinstance(x, (int, float)) for x in [d_carat, d_size]):
            raise ValueError("Carat and Size must be numbers")
            
        if d_cut not in cut_mapping:
            raise ValueError(f"Invalid cut value: {d_cut}")

        # Convert cut category to numerical value
        cut_numeric = cut_mapping[d_cut]
        
        # Prepare features
        features = np.array([[float(d_carat), float(cut_numeric), float(d_size)]])
        print(f"Features array: {features}")
        
        # Make prediction
        price = rf_regressor.predict(features)
        result = round(float(price[0]), 2)
        print(f"Prediction successful: ${result}")
        
        return result
    except Exception as e:
        error_msg = f"Error in prediction: {str(e)}"
        print(error_msg)
        raise Exception(error_msg)
# Define the Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# Diamond Price Predictor")
    gr.Markdown("Predict the price of a diamond based on its characteristics")
    
    with gr.Row():
        with gr.Column():
            carat = gr.Number(
                label="Carat Weight",
                minimum=0.2,
                maximum=5.0,
                step=0.01,
                value=1.0,
                interactive=True
            )
        with gr.Column():
            cut = gr.Dropdown(
                label="Cut Quality",
                choices=["Ideal", "Premium", "Good", "Very Good", "Fair"],
                value="Ideal",
                interactive=True
            )
        with gr.Column():
            size = gr.Number(
                label="Size (mm)",
                minimum=3.0,
                maximum=15.0,
                step=0.1,
                value=6.0,
                interactive=True
            )
    
    with gr.Row():
        predict_btn = gr.Button("Predict Price", variant="primary")
        clear_btn = gr.Button("Clear")
    
    output = gr.Number(
        label="Predicted Price ($)",
        interactive=False
    )
    
    error_box = gr.Textbox(label="Error Message", visible=False)
    
    def predict_and_handle_errors(carat, cut, size):
        try:
            return predict_price_model(carat, cut, size), gr.Textbox(visible=False)
        except Exception as e:
            return None, gr.Textbox(str(e), visible=True)
    
    predict_btn.click(
        fn=predict_and_handle_errors,
        inputs=[carat, cut, size],
        outputs=[output, error_box]
    )
    
    def clear_inputs():
        return [1.0, "Ideal", 6.0, "", None]
    
    clear_btn.click(
        fn=clear_inputs,
        outputs=[carat, cut, size, error_box, output]
    )
    
    examples = gr.Examples(
        examples=[
            [0.5, "Ideal", 5.0],
            [1.0, "Very Good", 6.5],
            [1.5, "Premium", 7.0]
        ],
        inputs=[carat, cut, size],
        outputs=output
    )

if __name__ == "__main__":
    demo.launch(share=True)

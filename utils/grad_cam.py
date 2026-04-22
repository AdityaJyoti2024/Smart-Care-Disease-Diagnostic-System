import numpy as np
import tensorflow as tf
import cv2

class GradCAM:
    def __init__(self, model, class_idx, layer_name=None):
        self.model = model
        self.class_idx = class_idx
        self.layer_name = layer_name
        if self.layer_name is None:
            self.layer_name = self.find_target_layer()

    def find_target_layer(self):
        for layer in reversed(self.model.layers):
            try:
                # Try accessing output shape via layer.output.shape
                if len(layer.output.shape) == 4:
                    return layer.name
            except Exception:
                # Fallback: check if 'conv' is in the name
                if 'conv' in layer.name.lower():
                    return layer.name
        raise ValueError("Could not find 4D layer. Cannot apply GradCAM.")

    def compute_heatmap(self, image_array, eps=1e-8):
        # Create a model that maps the input image to the activations of the last conv layer
        # as well as the output predictions
        grad_model = tf.keras.models.Model(
            inputs=[self.model.inputs],
            outputs=[self.model.get_layer(self.layer_name).output, self.model.output]
        )

        with tf.GradientTape() as tape:
            # Cast the image to float32
            inputs = tf.cast(image_array, tf.float32)
            # Watch the input variables
            tape.watch(inputs)
            # Compute activations and predictions
            (conv_outputs, predictions) = grad_model(inputs)
            # Get the loss for the target class
            loss = predictions[:, self.class_idx]

        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Compute the guided gradients
        cast_conv_outputs = tf.cast(conv_outputs > 0, "float32")
        cast_grads = tf.cast(grads > 0, "float32")
        guided_grads = cast_conv_outputs * cast_grads * grads
        
        # Remove batch dimension
        conv_outputs = conv_outputs[0]
        guided_grads = guided_grads[0]

        # Compute weights
        weights = tf.reduce_mean(guided_grads, axis=(0, 1))
        
        # Compute the class activation map
        cam = tf.reduce_sum(tf.multiply(weights, conv_outputs), axis=-1)

        # Apply ReLU
        cam = tf.maximum(cam, 0)
        
        # Resize heatmap to match image size (224, 224)
        heatmap = cv2.resize(cam.numpy(), (224, 224))
        
        # Normalize heatmap
        numer = heatmap - np.min(heatmap)
        denom = (np.max(heatmap) - np.min(heatmap)) + eps
        heatmap = numer / denom
        
        # Convert to uint8
        heatmap = (heatmap * 255).astype("uint8")
        return heatmap

    def overlay_heatmap(self, heatmap, image, alpha=0.5, colormap=cv2.COLORMAP_JET):
        heatmap_colored = cv2.applyColorMap(heatmap, colormap)
        # Ensure image is in 0-255 range and uint8
        if image.max() <= 1.0:
            image = (image * 255).astype("uint8")
        
        # Resize heatmap to match image if needed (though compute_heatmap handles this)
        if heatmap_colored.shape != image.shape:
             heatmap_colored = cv2.resize(heatmap_colored, (image.shape[1], image.shape[0]))

        output = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        return output

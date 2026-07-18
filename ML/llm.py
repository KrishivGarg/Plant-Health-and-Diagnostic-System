import numpy as np
import tensorflow as tf
from keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
validation_set = tf.keras.utils.image_dataset_from_directory(
    'valid',
    labels="inferred",
    label_mode="categorical",
    class_names=None,
    color_mode="rgb",
    batch_size=32,
    image_size=(128, 128),
    shuffle=True,
    seed=None,
    validation_split=None,
    subset=None,
    interpolation="bilinear",
    follow_links=False,
    crop_to_aspect_ratio=False
)
class_name = validation_set.class_names
print(class_name)
import tensorflow as tf
import tensorflow.keras.backend as K

# Define class weights dynamically
class_weights = tf.constant([0.51, 1.51, 1.95, 1.88, 1.88, 1.98, 1.87, 2.65, 0.76, 0.86, 0.91, 1.03, 0.25, 1.68, 1.52], dtype=tf.float32)

def disease_weighted_loss(y_true, y_pred):
    loss = K.categorical_crossentropy(y_true, y_pred)

    # Compute class-wise weight for each sample
    weight_map = tf.reduce_sum(y_true * class_weights, axis=1)

    # Apply the weight to the loss
    weighted_loss = loss * weight_map 

    return K.mean(weighted_loss + K.epsilon())  # Adding epsilon for numerical stability
from tensorflow.keras.models import load_model

custom_objects = {"disease_weighted_loss": disease_weighted_loss}
model = load_model("plant_classifier.h5", custom_objects=custom_objects)
import cv2
image_path = r'C:\Users\Krishiv Garg\Desktop\Project\ML\train\Coriander (unhealthy)\20241205_111434.jpg'
# Reading an image in default mode
img = cv2.imread(image_path)
img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB) #Converting BGR to RGB
# Displaying the image 
plt.imshow(img)
plt.title('Test Image')
plt.xticks([])
plt.yticks([])
plt.show()
image = tf.keras.preprocessing.image.load_img(image_path,target_size=(128,128))
input_arr = tf.keras.preprocessing.image.img_to_array(image)
input_arr = np.array([input_arr])  # Convert single image to a batch.
predictions = model.predict(input_arr)
result_index = np.argmax(predictions) #Return index of max element
# Displaying the disease prediction
model_prediction = class_name[result_index]
plt.imshow(img)
plt.title(f"Predicted image: {model_prediction}")
plt.xticks([])
plt.yticks([])
plt.show()
from transformers import pipeline
import os
# Function to get cure recommendation from LLM
def get_cure_recommendation(disease_class):
    
    disease_name = class_name[result_index]

    # Load a pre-trained LLM from Hugging Face
    generator = pipeline("text-generation", model="gpt2")  # You can use other models like "flan-t5"

    # Define the prompt for the LLM based on the disease class
    if "unhealthy" in disease_name.lower():
        prompt = f"Provide a detailed cure and prevention plan for {disease_name} in plants."
    else:
        prompt = f"Provide general tips for maintaining healthy {disease_name.split(' ')[0]} plants."

    # Generate the recommendation
    recommendation = generator(prompt, max_length=200, num_return_sequences=1, truncation=True)[0]["generated_text"]
    return recommendation

# Get cure recommendation from LLM
cure_recommendation = get_cure_recommendation(model_prediction)

# Display the results
print(f"Predicted Disease Class: {model_prediction}")
print(f"Recommendation:\n{cure_recommendation}")
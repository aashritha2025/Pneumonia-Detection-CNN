import matplotlib.pyplot as plt
import pickle

# Load training history
with open('history.pkl', 'rb') as f:
    history = pickle.load(f)

# Plot graphs
plt.plot(history['accuracy'])
plt.plot(history['val_accuracy'])

plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

# Save graph as image
plt.savefig("accuracy_graph.png")

# Show graph
plt.show()

print("Graph saved successfully!")
import numpy as np
import random

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0/(1.0+np.exp(-z))

def sigmoid_prime(z: np.ndarray) -> np.ndarray:
    return (1-sigmoid(z))*sigmoid(z)

class Network():
    def __init__(self, sizes):
        self.num_layers = len(sizes) # number of layers in the Neural Network
        self.sizes = sizes # number of neurons in each layer
        self.biases = [np.random.randn(y,1) for y in sizes[1:]] # biases for each layer (except input)
        self.weights = [np.random.randn(y,x) for x,y in zip(sizes[:-1],sizes[1:])] # weight matrix for going from i-th layer to i+1th
        # note: let the number of neurons in i and i+1 th layers be (x,y), the matrix to transform x-dimensional vector to y-dimensional, should have y rows and x columns
    
    def feedforward(self,a):
        """Return the output layer of the network, if "a" is input."""
        for b,w in zip(self.biases,self.weights): # biases and weights of each layer
            a = sigmoid(np.dot(w,a)+b) # matrix multiplication
        return a # output layer
    
    def SGD(self, training_data, epochs, mini_batch_size, eta, validation_data=None):
        """Train the neural network using mini-batch stochastic
        gradient descent.  The "training_data" is a list of tuples
        "(x, y)" representing the training inputs and the desired
        outputs.  The other non-optional parameters are
        self-explanatory.  If "validation_data" is provided then the
        network will be evaluated against the validation data after each
        epoch, and partial progress printed out.  This is useful for
        tracking progress, but slows things down substantially."""
        if validation_data: n_validation = len(validation_data) # number of examples in the validation data
        n = len(training_data) # number of examples
        
        for j in range(epochs):
            random.shuffle(training_data)
            mini_batches = [
                training_data[k:k+mini_batch_size] for k in range(0,n,mini_batch_size)] # dividing training data into batches for SGD
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch,eta)
            if validation_data:
                print(f"Epoch {j}: {self.evaluate(validation_data)} / {n_validation}") # show performance on validation data
            else:
                print(f"Epoch {j} complete!")
    
    def update_mini_batch(self, mini_batch, eta):
        """Update the network's weights and biases by applying
        gradient descent using backpropagation to a single mini batch.
        The "mini_batch" is a list of tuples "(x, y)", and "eta"
        is the learning rate."""
        grad_b = [np.zeros(b.shape) for b in self.biases] # initializing gradient of biases
        grad_w = [np.zeros(w.shape) for w in self.weights] # initializing gradient of weights
        for x, y in mini_batch: # summing gradients for all training examples in the batch
            delta_grad_b, delta_grad_w = self.backprop(x,y) # gradient for training example (x,y)
            grad_b = [gb+dgb for gb, dgb in zip(grad_b,delta_grad_b)] # summing
            grad_w = [gw+dgw for gw, dgw in zip(grad_w,delta_grad_w)] # summing
        self.weights = [w - (eta/len(mini_batch))*gw for w,gw in zip(self.weights,grad_w)] # gradient descent (weights)
        self.biases = [b - (eta/len(mini_batch))*gb for b,gb in zip(self.biases,grad_b)] # gradient descent (biases)

    def evaluate(self,validation_data):
        """Returns the number of correct answers found by the neural network"""
        results = [(np.argmax(self.feedforward(x)),y) for x,y in validation_data]
        return sum(int(x == y) for x,y in results)

    def backprop(self,x,y):
        """Returns a gradient of the cost function."""
        grad_w = [np.zeros(w.shape) for w in self.weights]
        grad_b = [np.zeros(b.shape) for b in self.biases]

        # Feedforward
        a = x # current layer
        activations = [x] # activations of each layer
        zs = [] # z vectors of each layer

        for b,w in zip(self.biases,self.weights):
            z = np.dot(w,a)+b # Next layer
            zs.append(z)
            a = sigmoid(z)
            activations.append(a)

        # Backward pass

        delta = self.cost_derivative(activations[-1], y) * sigmoid_prime(zs[-1])
        grad_b[-1] = delta
        grad_w[-1] = np.dot(delta,activations[-2].transpose())

        for l in range(2,self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)
            delta = np.dot(self.weights[-l+1].transpose(), delta) * sp
            grad_b[-l] = delta
            grad_w[-l] = np.dot(delta,activations[-l-1].transpose())
        return (grad_b,grad_w)

        
    def cost_derivative(self, output_activations, y):
        return (output_activations-y)
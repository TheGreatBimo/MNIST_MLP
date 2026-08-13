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
        gradient descent. This function uses matrix based approach over the loop based one."""
        if validation_data: n_validation = len(validation_data) # number of examples in the validation data
        n = len(training_data) # number of examples
        
        for j in range(epochs):
            random.shuffle(training_data)
            mini_batches = [training_data[k:k+mini_batch_size] for k in range(0,n,mini_batch_size)] # dividing training data into batches for SGD
            for mini_batch in mini_batches:
                X,Y = map(list,zip(*mini_batch))
                matrix_X = np.hstack(X) # putting all examples in the mini batch into a single matrix
                matrix_Y = np.hstack(Y)
                self.update_mini_batch(matrix_X, matrix_Y, eta)
            if validation_data:
                print(f"Epoch {j}: {self.evaluate(validation_data)} / {n_validation}") # show performance on validation data
            else:
                print(f"Epoch {j} complete!")

    def update_mini_batch(self, X, Y, eta):
        """Matrix based update_mini_batch()"""
        grad_b, grad_w = self.backprop(X,Y) # gradient for training example (x,y)
        m = X.shape[1]
        self.weights = [w - (eta/m)*gw for w,gw in zip(self.weights,grad_w)] # gradient descent (weights)
        self.biases = [b - (eta/m)*gb for b,gb in zip(self.biases,grad_b)] # gradient descent (biases)

    def backprop(self,X,Y):
        """Returns a gradient of the cost function."""
        grad_w = [np.zeros(w.shape) for w in self.weights]
        grad_b = [np.zeros(b.shape) for b in self.biases]

        # Feedforward
        a = X # current layer (for each example)
        activations = [X] # activations of each layer (for each example)
        zs = [] # z vectors of each layer 

        for b,w in zip(self.biases,self.weights):
            z = np.dot(w,a)+b # Next layer
            zs.append(z)
            a = sigmoid(z)
            activations.append(a)

        # Backward pass

        delta = self.cost_derivative(activations[-1], Y) * sigmoid_prime(zs[-1])
        grad_b[-1] = np.sum(delta,axis=1,keepdims=True)
        grad_w[-1] = np.dot(delta,activations[-2].transpose()) # issue here

        for l in range(2,self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)
            delta = np.dot(self.weights[-l+1].transpose(), delta) * sp
            grad_b[-l] = np.sum(delta,axis=1,keepdims=True)
            grad_w[-l] = np.dot(delta,activations[-l-1].transpose())
        return (grad_b,grad_w)
    
    def cost_derivative(self, output_activations, y):
        return (output_activations-y)
    
    def evaluate(self,validation_data):
        """Returns the number of correct answers found by the neural network"""
        results = [(np.argmax(self.feedforward(x)),y) for x,y in validation_data]
        return sum(int(x == y) for x,y in results)
import math
import random
class Layer:
  def __init__(self, numNodesIn, numNodesOut):
    self.numNodesIn = numNodesIn
    self.numNodesOut = numNodesOut

    self.weights = [[0.0 for _ in range(numNodesOut)]
                    for _ in range(numNodesIn)]

    self.biases = [0.0 for _ in range(numNodesOut)]

    self.costGradientW = [[0.0 for _ in range(numNodesOut)]
                          for _ in range(numNodesIn)]
    self.costGradientB = [0.0 for _ in range(numNodesOut)]

    self.activations = [0.0 for _ in range(numNodesOut)]
    self.weightedInputs = [0.0 for _ in range(numNodesOut)]

    self.InitialRandomWeights();


  def CalculateOutputs(self, inputs):

    self.inputs = inputs

    for nodeOut in range (self.numNodesOut):
      weightedInput = self.biases[nodeOut]

      for nodeIn in range (self.numNodesIn):

        weightedInput += (inputs[nodeIn] * self.weights[nodeIn][nodeOut])

      self.weightedInputs[nodeOut] = weightedInput
      self.activations[nodeOut] = self.ActivationFunction(weightedInput)

    return self.activations

  #ReLu activation
  def ActivationFunction(self, weightedInput):
    #return 1 / (1 + math.exp(-weightedInput))  #Sigmoid Activation
    return max(0, weightedInput)

  def ActivationDerivative(self, weightedInput):
    #activation = self.ActivationFunction(weightedInput)
    #return activation * (1 - activation) #Sigmoid Derivative
    return 1 if weightedInput > 0 else 0

  def NodeCost(self, outputActivation, expectedOutput):
    error = outputActivation - expectedOutput
    return error * error

  def NodeCostDerivative(self, outputActivation, expectedOutput):
    return 2 * (outputActivation - expectedOutput)

  def InitialRandomWeights(self):
    for nodeIn in range (self.numNodesIn):
      for nodeOut in range (self.numNodesOut):
        randomValue = random.uniform(-1, 1)
        self.weights[nodeIn][nodeOut] = random.gauss(0, math.sqrt(2/self.numNodesIn))

    for nodeOut in range (self.numNodesOut):
      self.biases[nodeOut] = random.uniform(-0.1, 0.1)

  def ApplyGradient(self, learnRate, batchSize):
    for nodeIn in range(self.numNodesIn):
      for nodeOut in range(self.numNodesOut):
        self.weights[nodeIn][nodeOut] -= ((self.costGradientW[nodeIn][nodeOut] / batchSize) * learnRate)
        self.costGradientW[nodeIn][nodeOut] = 0.0

    for nodeOut in range(self.numNodesOut):
      self.biases[nodeOut] -= ((self.costGradientB[nodeOut] / batchSize) * learnRate)
      self.costGradientB[nodeOut] = 0.0

  def UpdateGradients(self, nodeValues):
    for nodeOut in range(self.numNodesOut):
      for nodeIn in range(self.numNodesIn):
        derivativeCostWrtWeight = self.inputs[nodeIn] * nodeValues[nodeOut]

        self.costGradientW[nodeIn][nodeOut] += derivativeCostWrtWeight

      self.costGradientB[nodeOut] += nodeValues[nodeOut]

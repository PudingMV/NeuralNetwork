import numpy as np
import math
import random
from Layer import Layer

class NeuralNetwork:
  def __init__(self, layerSizes):
    self.layers = []

    for i in range(len(layerSizes) - 1):
      self.layers.append(Layer(layerSizes[i], layerSizes[i+1]))

  def CalculateOutputs(self, inputs):
    for i, layer in enumerate(self.layers):
      inputs = layer.CalculateOutputs(inputs)
      if i == len(self.layers) - 1:
        inputs = self.softMax(inputs)
    return inputs

  def Classify(self, inputs):
    outputs = self.CalculateOutputs(inputs)
    return outputs.index(max(outputs))

  def Cost(self, dataPoint):
    outputs = self.CalculateOutputs(dataPoint.inputs)
    outputLayer = self.layers[-1]
    cost = 0.0

    for nodeOut in range (len(outputs)):
      cost += outputLayer.NodeCost(outputs[nodeOut], dataPoint.expectedOutputs[nodeOut])

    return cost

  def TotalCost(self, data):
    totalCost = 0.0

    for dataPoint in data :
      totalCost += self.Cost(dataPoint)
    return totalCost / len(data)

  def Learn(self, trainingData, learnRate):
    for layer in self.layers:
      for i in range(layer.numNodesIn):
        for j in range(layer.numNodesOut):
          layer.costGradientW[i][j] = 0.0
      for j in range(layer.numNodesOut):
        layer.costGradientB[j] = 0.0

    for dP in trainingData:
      self.UpdateAllGradients(dP)


    for layer in self.layers:
      layer.ApplyGradient(learnRate, len(trainingData))

  def UpdateAllGradients(self, dataPoint):
    outputs = [dataPoint.inputs]
    current = dataPoint.inputs
    for layer in self.layers:
      current = layer.CalculateOutputs(current)
      outputs.append(current)

    outputLayer = self.layers[-1]
    nodeValues = []
    for i in range(outputLayer.numNodesOut):
      nodeValues.append(
        outputLayer.activations[i] - dataPoint.expectedOutputs[i])
      """nodeValues.append(
        outputLayer.ActivationDerivative(outputLayer.weightedInputs[i]) * 
        outputLayer.NodeCostDerivative(outputLayer.activations[i], dataPoint.expectedOutputs[i]) #for Sigmoid
      )"""

    outputLayer.UpdateGradients(nodeValues)

    for l in range(len(self.layers) - 2, -1, -1):
      hiddenLayer = self.layers[l]
      nextLayer = self.layers[l+1]
      nodeValuesNext = nodeValues
      nodeValues = []
      for i in range(hiddenLayer.numNodesOut):
        val = 0.0
        for j in range(nextLayer.numNodesOut):
          val += nextLayer.weights[i][j] * nodeValuesNext[j]
        val *= hiddenLayer.ActivationDerivative(hiddenLayer.weightedInputs[i])
        nodeValues.append(val)
      hiddenLayer.UpdateGradients(nodeValues)

  def softMax(self, values):
    maxVal = max(values)
    exps = [math.exp(v - maxVal) for v in values]
    sumExp = sum(exps)
    return [e / sumExp for e in exps]

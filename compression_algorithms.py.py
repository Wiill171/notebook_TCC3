import numpy as np
import zlib
import lz4.frame
import zstandard as zstd
import snappy
import blosc
from collections import Counter
import heapq
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class HuffmanNode:
    def __init__(self, char, freq):
        self.char = char
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq

class HuffmanEncoder:
    def __init__(self):
        self.codes = {}
    
    def build_tree(self, text):
        frequency = Counter(text)
        heap = [HuffmanNode(char, freq) for char, freq in frequency.items()]
        heapq.heapify(heap)
        
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            merged = HuffmanNode(None, left.freq + right.freq)
            merged.left = left
            merged.right = right
            heapq.heappush(heap, merged)
            
        return heap[0]
    
    def build_codes(self, node, current_code=""):
        if node is None:
            return
        
        if node.char is not None:
            self.codes[node.char] = current_code
            return
        
        self.build_codes(node.left, current_code + "0")
        self.build_codes(node.right, current_code + "1")
    
    def encode(self, text):
        root = self.build_tree(text)
        self.build_codes(root)
        encoded_text = ''.join(self.codes[char] for char in text)
        return encoded_text, self.codes

class LZ77Encoder:
    def __init__(self, window_size=4096):
        self.window_size = window_size
    
    def encode(self, data):
        i = 0
        output = []
        
        while i < len(data):
            match = self.find_longest_match(data, i)
            
            if match:
                (distance, length) = match
                output.append((distance, length, data[i + length]))
                i += length + 1
            else:
                output.append((0, 0, data[i]))
                i += 1
                
        return output
    
    def find_longest_match(self, data, current_pos):
        end = min(current_pos + self.window_size, len(data))
        best_match = None
        best_length = 0
        
        for j in range(max(0, current_pos - self.window_size), current_pos):
            length = 0
            while (current_pos + length < end and 
                   data[j + length] == data[current_pos + length]):
                length += 1
                
            if length > best_length:
                best_length = length
                best_match = (current_pos - j, length)
                
        return best_match

class AutoencoderCompressor:
    def __init__(self, encoding_dim=32):
        self.encoding_dim = encoding_dim
        self.autoencoder = None
        self.is_trained = False
    
    def build_model(self, input_dim):
        input_layer = keras.Input(shape=(input_dim,))
        
        # Encoder
        encoded = layers.Dense(128, activation='relu')(input_layer)
        encoded = layers.Dense(64, activation='relu')(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(encoded)
        
        # Decoder
        decoded = layers.Dense(64, activation='relu')(encoded)
        decoded = layers.Dense(128, activation='relu')(decoded)
        decoded = layers.Dense(input_dim, activation='sigmoid')(decoded)
        
        self.autoencoder = keras.Model(input_layer, decoded)
        self.autoencoder.compile(optimizer='adam', loss='mse')
    
    def train(self, data, epochs=50, batch_size=32):
        self.build_model(data.shape[1])
        self.autoencoder.fit(data, data, epochs=epochs, batch_size=batch_size, verbose=0)
        self.is_trained = True
    
    def compress(self, data):
        if not self.is_trained:
            raise ValueError("Autoencoder must be trained before compression")
        
        encoder = keras.Model(inputs=self.autoencoder.input, 
                            outputs=self.autoencoder.layers[3].output)
        compressed = encoder.predict(data, verbose=0)
        return compressed

class CompressionAlgorithms:
    @staticmethod
    def huffman_compress(data):
        encoder = HuffmanEncoder()
        encoded_text, codes = encoder.encode(data)
        return encoded_text, codes
    
    @staticmethod
    def lz77_compress(data):
        encoder = LZ77Encoder()
        return encoder.encode(data)
    
    @staticmethod
    def lz4_compress(data):
        return lz4.frame.compress(data)
    
    @staticmethod
    def zstd_compress(data):
        return zstd.compress(data)
    
    @staticmethod
    def snappy_compress(data):
        return snappy.compress(data)
    
    @staticmethod
    def blosc_compress(data):
        return blosc.compress(data, typesize=8)
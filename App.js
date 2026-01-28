import { Buffer } from 'buffer';
import { Asset } from 'expo-asset';
import { CameraView, useCameraPermissions } from 'expo-camera';
import * as FileSystem from 'expo-file-system/legacy';
import * as ImageManipulator from 'expo-image-manipulator';
import * as ImagePicker from 'expo-image-picker';
import { InferenceSession, Tensor } from 'onnxruntime-react-native';
import { useEffect, useState } from 'react';
import {
    ActivityIndicator,
    Alert,
    Image,
    SafeAreaView,
    ScrollView,
    StyleSheet,
    Text,
    TouchableOpacity,
    View,
} from 'react-native';

// Import class mapping
const classMapping = require('./idx_to_class.json');

export default function App() {
  const [permission, requestPermission] = useCameraPermissions();
  const [cameraRef, setCameraRef] = useState(null);
  const [capturedImage, setCapturedImage] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [session, setSession] = useState(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [showCamera, setShowCamera] = useState(false);

  useEffect(() => {
    if (!permission || !permission.granted) {
      requestPermission();
    }
  }, [permission]);

  useEffect(() => {
    loadModel();
  }, []);

  const loadModel = async () => {
    try {
      console.log('Loading ONNX model...');
      
      const modelAsset = Asset.fromModule(require('./assets/amharic_model_fixed.ort'));
      await modelAsset.downloadAsync();
      
      const modelUri = modelAsset.localUri || modelAsset.uri;
      console.log('Model URI:', modelUri);
      
      const sessionInstance = await InferenceSession.create(modelUri);
      setSession(sessionInstance);
      setModelLoaded(true);
      
      console.log('✓ Model loaded successfully!');
      
    } catch (error) {
      console.error('Error loading model:', error);
      Alert.alert('Model Loading Error', `Failed to load model: ${error.message}`);
    }
  };

  const takePicture = async () => {
    if (cameraRef) {
      try {
        const photo = await cameraRef.takePictureAsync({
          quality: 1,
          base64: false,
        });
        setCapturedImage(photo.uri);
        setShowCamera(false);
        processImage(photo.uri);
      } catch (error) {
        console.error('Error taking picture:', error);
        Alert.alert('Error', 'Failed to capture image');
      }
    }
  };

  const pickImage = async () => {
    try {
      const result = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ImagePicker.MediaTypeOptions.Images,
        allowsEditing: true,
        aspect: [1, 1],
        quality: 1,
      });

      if (!result.canceled) {
        setCapturedImage(result.assets[0].uri);
        processImage(result.assets[0].uri);
      }
    } catch (error) {
      console.error('Error picking image:', error);
      Alert.alert('Error', 'Failed to pick image');
    }
  };
const preprocessImage = async (imageUri) => {
  try {
    console.log('Preprocessing image...');
    
    // 1. Resize to 128x128 (Matches your training code)
    const manipResult = await ImageManipulator.manipulateAsync(
      imageUri,
      [{ resize: { width: 128, height: 128 } }],
      { compress: 1, format: ImageManipulator.SaveFormat.JPEG }
    );

    // 2. Read as base64 using legacy API for stability
    const base64 = await FileSystem.readAsStringAsync(manipResult.uri, {
      encoding: 'base64', 
    });

    const buffer = Buffer.from(base64, 'base64');
    const byteArray = new Uint8Array(buffer);
    
    const width = 128;
    const height = 128;
    const pixelArray = new Float32Array(3 * width * height);

    for (let i = 0; i < width * height; i++) {
      // Since your training used .convert('L'), we treat each pixel as grayscale.
      // We divide by 255.0 to match: img = np.array(img, dtype=np.float32) / 255.0
      const byteValue = byteArray[i] || 0;
      const normalizedValue = byteValue / 255.0;

      // 3. Match stacking: img = np.stack([img]*3, axis=0)
      // This fills the Red, Green, and Blue planes with the exact same grayscale value
      pixelArray[i] = normalizedValue;                         // Red Plane
      pixelArray[i + (width * height)] = normalizedValue;      // Green Plane
      pixelArray[i + (2 * width * height)] = normalizedValue;  // Blue Plane
    }
    
    console.log('✓ Image preprocessed: Grayscale-Stacked-3-Channel');
    return pixelArray;
    
  } catch (error) {
    console.error('Error preprocessing image:', error);
    throw error;
  }
};
  
const processImage = async (imageUri) => {
  if (!session || !modelLoaded) {
    Alert.alert('Error', 'Model not loaded yet. Please wait...');
    return;
  }

  setIsProcessing(true);
  setPrediction(null);

  try {
    console.log('Starting inference...');
    const imageArray = await preprocessImage(imageUri);
    
    // Create ONNX tensor with shape [1, 3, 128, 128]
    const inputTensor = new Tensor('float32', imageArray, [1, 3, 128, 128]);
    
    // IMPORTANT: Verify if your model input name is 'input' or 'input.1'
    // You can check this in the console logs from when the model loads
    const feeds = { input: inputTensor }; 
    const results = await session.run(feeds);
    
    // Use the first output available if the name is dynamic
    const outputName = Object.keys(results)[0];
    const logits = results[outputName].data;
    
    // Apply softmax to convert logits to probabilities
    const expScores = Array.from(logits).map(x => Math.exp(x));
    const sumExp = expScores.reduce((a, b) => a + b, 0);
    const probabilities = expScores.map(x => x / sumExp);
    
    let maxIndex = 0;
    let maxProb = probabilities[0];
    
    for (let i = 1; i < probabilities.length; i++) {
      if (probabilities[i] > maxProb) {
        maxProb = probabilities[i];
        maxIndex = i;
      }
    }

    const className = classMapping[maxIndex.toString()] || `Class ${maxIndex}`;
    const allPredictions = probabilities.map((prob, idx) => ({
      class: idx,
      label: classMapping[idx.toString()] || `Class ${idx}`,
      probability: prob
    })).sort((a, b) => b.probability - a.probability);

    setPrediction({
      class: maxIndex,
      label: className,
      confidence: maxProb,
      allPredictions: allPredictions
    });
    
  } catch (error) {
    console.error('Error processing image:', error);
    Alert.alert('Processing Error', `Failed: ${error.message}`);
  } finally {
    setIsProcessing(false);
  }
};
  if (!modelLoaded) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color="#007AFF" />
        <Text style={styles.loadingText}>Loading AI Model...</Text>
      </View>
    );
  }

  if (permission === null) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color="#007AFF" />
        <Text style={styles.loadingText}>Requesting camera permission...</Text>
      </View>
    );
  }

  if (permission === false) {
    return (
      <View style={styles.loadingContainer}>
        <Text style={styles.errorText}>📷 No Camera Access</Text>
        <Text style={styles.errorSubtext}>
          Please enable camera permissions in settings
        </Text>
      </View>
    );
  }

  return (
    <SafeAreaView style={styles.container}>
      <ScrollView contentContainerStyle={styles.scrollContent}>
        <View style={styles.header}>
          <Text style={styles.title}> Amharic Character</Text>
          <Text style={styles.subtitle}>Recognition</Text>
          <View style={styles.badge}>
            <Text style={styles.badgeText}>✓ Model Loaded</Text>
          </View>
        </View>

        {!showCamera && !capturedImage && (
          <View style={styles.instructionContainer}>
            <Text style={styles.instructionText}>
              📸 Take a photo or select an image of an Amharic character
            </Text>
          </View>
        )}

        {!showCamera && (
          <View style={styles.buttonContainer}>
            <TouchableOpacity
              style={styles.button}
              onPress={() => setShowCamera(true)}
            >
              <Text style={styles.buttonIcon}>📷</Text>
              <Text style={styles.buttonText}>Take Photo</Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={[styles.button, styles.secondaryButton]}
              onPress={pickImage}
            >
              <Text style={styles.buttonIcon}>🖼️</Text>
              <Text style={styles.buttonText}>Choose from Gallery</Text>
            </TouchableOpacity>
          </View>
        )}
{showCamera && (
  <View style={styles.cameraContainer}>
    <CameraView
      style={styles.camera}
      facing="back"
      ref={(ref) => setCameraRef(ref)}
    >
      <View style={styles.cameraOverlay}>
        <View style={styles.captureFrame}>
          <Text style={styles.frameText}>Position character here</Text>
        </View>
      </View>
    </CameraView>
    
    <View style={styles.cameraControls}>
      <TouchableOpacity 
        style={styles.cancelButton} 
        onPress={() => setShowCamera(false)}
      >
        <Text style={{ color: 'white' }}>Cancel</Text>
      </TouchableOpacity>

      <TouchableOpacity 
        style={styles.captureButton} 
        onPress={takePicture}
      >
        <View style={styles.captureButtonInner} />
      </TouchableOpacity>
      
      {/* Ensure no text or spaces exist here */}
      <View style={{ width: 60 }} />
    </View>
  </View>
)}

        {capturedImage && !showCamera && (
          <View style={styles.imageContainer}>
            <Text style={styles.sectionTitle}>📸 Captured Image</Text>
            <View style={styles.imageWrapper}>
              <Image source={{ uri: capturedImage }} style={styles.image} />
            </View>
          </View>
        )}

        {isProcessing && (
          <View style={styles.processingContainer}>
            <ActivityIndicator size="large" color="#007AFF" />
            <Text style={styles.processingText}>🔍 Analyzing character...</Text>
            <Text style={styles.processingSubtext}>Using your trained model</Text>
          </View>
        )}

        {prediction && !isProcessing && (
          <View style={styles.resultContainer}>
            <Text style={styles.sectionTitle}>✨ Prediction Result</Text>
            
            <View style={styles.predictionCard}>
              <View style={styles.mainPrediction}>
                <Text style={styles.predictionLabel}>{prediction.label}</Text>
                <View style={styles.confidenceBar}>
                  <View 
                    style={[
                      styles.confidenceFill, 
                      { 
                        width: `${prediction.confidence * 100}%`,
                        backgroundColor: prediction.confidence > 0.7 ? '#4CAF50' : 
                                       prediction.confidence > 0.4 ? '#FF9800' : '#F44336'
                      }
                    ]} 
                  />
                </View>
                <Text style={styles.predictionConfidence}>
                  Confidence: {(prediction.confidence * 100).toFixed(1)}%
                </Text>
              </View>

              <View style={styles.divider} />

              <Text style={styles.otherPredictionsTitle}>Top 5 Predictions:</Text>
              {prediction.allPredictions.slice(0, 5).map((pred, idx) => (
                <View key={idx} style={styles.predictionRow}>
                  <Text style={styles.predictionRowLabel}>
                    {idx + 1}. {pred.label}
                  </Text>
                  <View style={styles.probBar}>
                    <View 
                      style={[
                        styles.probBarFill, 
                        { width: `${pred.probability * 100}%` }
                      ]} 
                    />
                  </View>
                  <Text style={styles.predictionRowProb}>
                    {(pred.probability * 100).toFixed(1)}%
                  </Text>
                </View>
              ))}
            </View>
          </View>
        )}

        {capturedImage && (
          <TouchableOpacity
            style={[styles.button, styles.resetButton]}
            onPress={() => {
              setCapturedImage(null);
              setPrediction(null);
            }}
          >
            <Text style={styles.buttonText}>🔄 Try Another Image</Text>
          </TouchableOpacity>
        )}

        <View style={styles.footer}>
          <Text style={styles.footerText}>Powered by ONNX Runtime</Text>
          <Text style={styles.footerSubtext}>
            Using your trained PyTorch model
          </Text>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#f8f9fa',
  },
  loadingContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: '#f8f9fa',
    padding: 20,
  },
  loadingText: {
    marginTop: 15,
    fontSize: 18,
    fontWeight: '600',
    color: '#333',
  },
  errorText: {
    fontSize: 20,
    fontWeight: '600',
    color: '#333',
    textAlign: 'center',
  },
  errorSubtext: {
    marginTop: 10,
    fontSize: 14,
    color: '#666',
    textAlign: 'center',
    paddingHorizontal: 40,
  },
  scrollContent: {
    padding: 20,
    paddingBottom: 40,
  },
  header: {
    alignItems: 'center',
    marginBottom: 20,
    marginTop: 10,
  },
  title: {
    fontSize: 28,
    fontWeight: 'bold',
    color: '#1a1a1a',
  },
  subtitle: {
    fontSize: 24,
    fontWeight: '600',
    color: '#007AFF',
    marginTop: 5,
  },
  badge: {
    backgroundColor: '#4CAF50',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 15,
    marginTop: 10,
  },
  badgeText: {
    color: 'white',
    fontSize: 12,
    fontWeight: '600',
  },
  instructionContainer: {
    backgroundColor: '#e3f2fd',
    padding: 15,
    borderRadius: 10,
    marginBottom: 20,
  },
  instructionText: {
    fontSize: 14,
    color: '#1976d2',
    textAlign: 'center',
    lineHeight: 20,
  },
  buttonContainer: {
    gap: 15,
    marginBottom: 20,
  },
  button: {
    backgroundColor: '#007AFF',
    padding: 18,
    borderRadius: 12,
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'center',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 4,
    elevation: 3,
  },
  buttonIcon: {
    fontSize: 24,
    marginRight: 10,
  },
  secondaryButton: {
    backgroundColor: '#5856D6',
  },
  resetButton: {
    backgroundColor: '#FF3B30',
    marginTop: 20,
  },
  buttonText: {
    color: 'white',
    fontSize: 16,
    fontWeight: '600',
  },
  cameraContainer: {
    height: 550,
    marginBottom: 20,
    borderRadius: 15,
    overflow: 'hidden',
    backgroundColor: '#000',
  },
  camera: {
    flex: 1,
  },
  cameraOverlay: {
    flex: 1,
    backgroundColor: 'transparent',
    justifyContent: 'center',
    alignItems: 'center',
  },
  captureFrame: {
    width: 280,
    height: 280,
    borderWidth: 3,
    borderColor: '#fff',
    borderRadius: 15,
    backgroundColor: 'rgba(255, 255, 255, 0.1)',
    justifyContent: 'flex-end',
    padding: 15,
  },
  frameText: {
    color: '#fff',
    fontSize: 14,
    textAlign: 'center',
    backgroundColor: 'rgba(0, 0, 0, 0.5)',
    padding: 8,
    borderRadius: 5,
  },
  cameraControls: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 20,
    paddingHorizontal: 20,
    backgroundColor: 'rgba(0,0,0,0.8)',
  },
  captureButton: {
    width: 70,
    height: 70,
    borderRadius: 35,
    backgroundColor: 'white',
    justifyContent: 'center',
    alignItems: 'center',
  },
  captureButtonInner: {
    width: 60,
    height: 60,
    borderRadius: 30,
    backgroundColor: '#FF3B30',
  },
  cancelButton: {
    backgroundColor: 'rgba(255, 255, 255, 0.3)',
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 25,
  },
  imageContainer: {
    marginBottom: 20,
  },
  sectionTitle: {
    fontSize: 18,
    fontWeight: '600',
    marginBottom: 12,
    color: '#1a1a1a',
  },
  imageWrapper: {
    borderRadius: 12,
    overflow: 'hidden',
    backgroundColor: '#fff',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 4,
    elevation: 3,
  },
  image: {
    width: '100%',
    height: 300,
    resizeMode: 'contain',
  },
  processingContainer: {
    alignItems: 'center',
    padding: 30,
    backgroundColor: '#fff',
    borderRadius: 12,
    marginVertical: 20,
  },
  processingText: {
    marginTop: 15,
    fontSize: 16,
    color: '#333',
    fontWeight: '500',
  },
  processingSubtext: {
    marginTop: 5,
    fontSize: 12,
    color: '#666',
  },
  resultContainer: {
    marginTop: 20,
  },
  predictionCard: {
    backgroundColor: 'white',
    padding: 20,
    borderRadius: 12,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 8,
    elevation: 5,
  },
  mainPrediction: {
    alignItems: 'center',
    marginBottom: 15,
  },
  predictionLabel: {
    fontSize: 48,
    fontWeight: 'bold',
    color: '#007AFF',
    marginBottom: 15,
  },
  confidenceBar: {
    width: '100%',
    height: 10,
    backgroundColor: '#e0e0e0',
    borderRadius: 5,
    marginBottom: 8,
    overflow: 'hidden',
  },
  confidenceFill: {
    height: '100%',
    borderRadius: 5,
  },
  predictionConfidence: {
    fontSize: 16,
    color: '#666',
    fontWeight: '500',
  },
  divider: {
    height: 1,
    backgroundColor: '#e0e0e0',
    marginVertical: 15,
  },
  otherPredictionsTitle: {
    fontSize: 14,
    fontWeight: '600',
    color: '#666',
    marginBottom: 10,
  },
  predictionRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 10,
    borderBottomWidth: 1,
    borderBottomColor: '#f0f0f0',
  },
  predictionRowLabel: {
    fontSize: 14,
    color: '#333',
    flex: 1,
  },
  probBar: {
    width: 60,
    height: 6,
    backgroundColor: '#e0e0e0',
    borderRadius: 3,
    marginHorizontal: 10,
    overflow: 'hidden',
  },
  probBarFill: {
    height: '100%',
    backgroundColor: '#007AFF',
    borderRadius: 3,
  },
  predictionRowProb: {
    fontSize: 14,
    color: '#007AFF',
    fontWeight: '500',
    width: 50,
    textAlign: 'right',
  },
  footer: {
    marginTop: 30,
    alignItems: 'center',
  },
  footerText: {
    fontSize: 12,
    color: '#999',
  },
  footerSubtext: {
    fontSize: 11,
    color: '#bbb',
    marginTop: 4,
  },
});
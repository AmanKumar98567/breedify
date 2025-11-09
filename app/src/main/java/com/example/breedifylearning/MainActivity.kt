package com.example.breedifylearning

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import coil.compose.rememberAsyncImagePainter
import com.example.breedifylearning.ui.theme.BreedifylearningTheme
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import androidx.activity.compose.rememberLauncherForActivityResult

import coil.compose.rememberAsyncImagePainter

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            BreedifylearningTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    ImageClassifierScreen()
                }
            }
        }
    }
}

@Composable
fun ImageClassifierScreen() {
    val context = LocalContext.current
    var imageUri by remember { mutableStateOf<Uri?>(null) }
    var prediction by remember { mutableStateOf<String>("") }

    // Gallery picker
    val launcher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        imageUri = uri
        uri?.let {
            val bitmap = uriToBitmap(context, it)
            val inputBuffer = preprocessImage(bitmap, 224)

            // Load model from assets (replace with Firebase model if needed)
            val interpreter = Interpreter(loadModelFile(context, "model.tflite"))

            val output = Array(1) { FloatArray(2) } // 2 labels
            interpreter.run(inputBuffer, output)

            val predictedIndex = output[0].indices.maxByOrNull { output[0][it] } ?: -1
            prediction = if (predictedIndex == 0) "Label A" else "Label B"
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Button(onClick = { launcher.launch("image/*") }) {
            Text("Pick Image from Gallery")
        }

        Spacer(modifier = Modifier.height(16.dp))

        imageUri?.let {
            Image(
                painter = rememberAsyncImagePainter(it),
                contentDescription = null,
                modifier = Modifier.size(200.dp)
            )
        }

        Spacer(modifier = Modifier.height(16.dp))

        if (prediction.isNotEmpty()) {
            Text("Prediction: $prediction", style = MaterialTheme.typography.titleLarge)
        }
    }
}

fun uriToBitmap(context: Context, uri: Uri): Bitmap {
    val source = ImageDecoder.createSource(context.contentResolver, uri)
    return ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
        decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE) // ✅ Forces a mutable, software bitmap
    }.copy(Bitmap.Config.ARGB_8888, true) // ✅ ensures we can read pixels
}

fun preprocessImage(bitmap: Bitmap, imageSize: Int): ByteBuffer {
    val scaledBitmap = Bitmap.createScaledBitmap(bitmap, imageSize, imageSize, true)
    val byteBuffer = ByteBuffer.allocateDirect(imageSize * imageSize * 3)
    byteBuffer.order(ByteOrder.nativeOrder())

    val intValues = IntArray(imageSize * imageSize)
    scaledBitmap.getPixels(intValues, 0, scaledBitmap.width, 0, 0,
        scaledBitmap.width, scaledBitmap.height)

    for (pixel in intValues) {
        val r = ((pixel shr 16) and 0xFF).toByte()
        val g = ((pixel shr 8) and 0xFF).toByte()
        val b = (pixel and 0xFF).toByte()
        byteBuffer.put(r)
        byteBuffer.put(g)
        byteBuffer.put(b)
    }
    return byteBuffer
}


// Load .tflite model from assets
@Throws(IOException::class)
fun loadModelFile(context: Context, modelName: String): ByteBuffer {
    val fileDescriptor = context.assets.openFd(modelName)
    val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
    val fileChannel = inputStream.channel
    val startOffset = fileDescriptor.startOffset
    val declaredLength = fileDescriptor.declaredLength
    return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
}

@Preview(showBackground = true)
@Composable
fun PreviewScreen() {
    BreedifylearningTheme {
        ImageClassifierScreen()
    }
}

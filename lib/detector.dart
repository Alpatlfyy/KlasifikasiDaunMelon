// detector_page.dart - Improved OOD Detection
import 'dart:io';
import 'dart:typed_data';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:camera/camera.dart';
import 'package:google_generative_ai/google_generative_ai.dart';
import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_database/firebase_database.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'hasil_page.dart';

// Import service yang sudah diperbaiki
import 'model_service.dart';

// --- PENTING: GANTI DENGAN API KEY ANDA ---
const apiKey = "AIzaSyDhmVv9E88sPBeYB3mem28yUPVg_EnrDHw"; // GANTI DENGAN API KEY ANDA

// Asumsi: cameras diinisialisasi di main/sebelum navigasi
late List<CameraDescription> cameras;

class DetectorPage extends StatefulWidget {
  const DetectorPage({super.key});

  @override
  State<DetectorPage> createState() => _DetectorPageState();
}

class _DetectorPageState extends State<DetectorPage> with WidgetsBindingObserver {
  File? _image;
  final ImagePicker _picker = ImagePicker();

  // Camera & Gemini State
  CameraController? _cameraController;
  bool _isCameraInitialized = false;
  bool _isAnalyzing = false;
  final model = GenerativeModel(model: 'gemini-2.5-flash', apiKey: apiKey);

  // Model Service State
  late ModelService _modelService;
  bool _isTfliteInitialized = false;

  // === OOD DETECTION THRESHOLDS (sama seperti Python) ===
  static const double MIN_CONFIDENCE = 0.55;
  static const double MIN_TOP_GAP = 0.50;
  static const double MAX_ENTROPY_THRESHOLD = 1.0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initializeFirebase();
    _initializeCamera();
    _initializeTFLite();
  }

  Future<void> _initializeFirebase() async {
    try {
      await Firebase.initializeApp();
      print("✅ Firebase berhasil diinisialisasi");
    } catch (e) {
      print("❌ Gagal inisialisasi Firebase: $e");
    }
  }

  Future<void> _initializeTFLite() async {
    _modelService = ModelService();
    try {
      await _modelService.initialize();
      if (mounted) {
        setState(() => _isTfliteInitialized = true);
        print("✅ Model TFLite berhasil dimuat");
      }
    } catch (e) {
      print("❌ Error inisialisasi TFLite: $e");
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text("Error TFLite: Gagal memuat model - $e"),
            backgroundColor: Colors.red,
          ),
        );
      }
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final CameraController? cameraController = _cameraController;
    if (cameraController == null || !cameraController.value.isInitialized) return;
    if (state == AppLifecycleState.inactive) {
      cameraController.dispose();
      _modelService.dispose();
    } else if (state == AppLifecycleState.resumed) {
      _initializeCamera();
      _initializeTFLite();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _cameraController?.dispose();
    _modelService.dispose();
    super.dispose();
  }

  Future<void> _initializeCamera() async {
    try {
      cameras = await availableCameras();
      final CameraDescription backCamera = cameras.firstWhere(
            (camera) => camera.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );

      _cameraController = CameraController(
        backCamera,
        ResolutionPreset.high,
        enableAudio: false,
      );

      await _cameraController!.initialize();
      if (!mounted) return;

      setState(() {
        _isCameraInitialized = true;
      });
    } on CameraException catch (e) {
      print("Camera Error: $e");
      setState(() {
        _isCameraInitialized = false;
      });
    }
  }

  // === FUNGSI OOD DETECTION (Ported dari Python) ===
  
  /// Hitung entropy dari distribusi probabilitas
  double _calculateEntropy(List<double> predictions) {
    double entropy = 0.0;
    for (var p in predictions) {
      if (p > 1e-10) {
        entropy += -p * math.log(p);
      }
    }
    return entropy;
  }

  /// Multi-criteria OOD detection
  Map<String, dynamic> _isOutOfDistribution(
      List<double> predictions, 
      double topConf, 
      double topGap
  ) {
    final entropy = _calculateEntropy(predictions);

    // Criterion 1: Low confidence
    if (topConf < MIN_CONFIDENCE) {
      return {
        'isOOD': true,
        'reason': 'Confidence terlalu rendah (${(topConf * 100).toStringAsFixed(1)}% < ${(MIN_CONFIDENCE * 100).toStringAsFixed(0)}%)',
        'entropy': entropy,
      };
    }

    // Criterion 2: Small gap between top predictions
    if (topGap < MIN_TOP_GAP) {
      return {
        'isOOD': true,
        'reason': 'Model bingung - gap antar prediksi terlalu kecil (${(topGap * 100).toStringAsFixed(1)}%)',
        'entropy': entropy,
      };
    }

    // Criterion 3: High entropy (uniform distribution)
    if (entropy > MAX_ENTROPY_THRESHOLD) {
      return {
        'isOOD': true,
        'reason': 'Distribusi probabilitas terlalu merata (entropy: ${entropy.toStringAsFixed(2)})',
        'entropy': entropy,
      };
    }

    // Criterion 4: Check if predictions are too uniform
    final maxPred = predictions.reduce(math.max);
    final meanPred = predictions.reduce((a, b) => a + b) / predictions.length;
    if (maxPred < 2 * meanPred) {
      return {
        'isOOD': true,
        'reason': 'Tidak ada prediksi yang dominan',
        'entropy': entropy,
      };
    }

    return {
      'isOOD': false,
      'reason': null,
      'entropy': entropy,
    };
  }

  String _cleanResultText(String rawText) {
    String cleaned = rawText;
    cleaned = cleaned.replaceAll(RegExp(r'^\s*#{1,6}\s*', multiLine: true), '');
    cleaned = cleaned.replaceAll(RegExp(r'(\*\*|__|\*|_)'), '');
    cleaned = cleaned.replaceAll('~~', '');
    cleaned = cleaned.replaceAll(RegExp(r'\n{2,}'), '\n');
    cleaned = cleaned.trim();
    return cleaned;
  }

  Future<void> _performDetectionGemini() async {
    if (_image == null || _isAnalyzing) return;

    setState(() {
      _isAnalyzing = true;
    });

    try {
      const String prompt = """
Sebagai ahli botani, analisis gambar daun melon ini.
Berikan respons dalam format Markdown yang rapi dan jelas. Gunakan emoji di setiap judul.
Jika gambar tidak jelas, bukan daun, atau sehat, beritahu dengan sopan.
Jika ada penyakit, ikuti format ini dengan ketat:

**🌿 Nama Penyakit**
*Nama ilmiah penyakit (jika relevan)*

**📋 Gejala Utama**
- Jelaskan gejala visual yang paling umum secara poin.
- Tambahkan poin gejala lain jika ada.

**🔬 Penyebab & Pemicu**
Jelaskan secara singkat apa yang menyebabkan penyakit ini (misalnya jamur, bakteri, atau kondisi lingkungan).

**💊 Rekomendasi Penanganan**
1.  **Langkah Awal:** Berikan langkah pertama yang paling penting dan mudah dilakukan.
2.  **Perawatan Lanjutan:** Jelaskan metode perawatan lebih lanjut (misalnya penggunaan fungisida/pestisida spesifik).
3.  **Metode Organik:** Berikan alternatif penanganan organik jika memungkinkan.

**🛡️ Tindakan Pencegahan**
1.  **Pencegahan 1:** Berikan tips pencegahan yang paling efektif.
2.  **Pencegahan 2:** Tambahkan tips lain.

---
*Disclaimer: Analisis ini dihasilkan oleh AI sebagai panduan awal. Konsultasikan dengan ahli pertanian untuk diagnosis pasti.*
""";

      final Uint8List bytes = await _image!.readAsBytes();
      final String mimeType = _image!.path.endsWith('.png') ? 'image/png' : 'image/jpeg';

      final content = Content.multi([
        TextPart(prompt),
        DataPart(mimeType, bytes),
      ]);

      final response = await model.generateContent([content]);
      final geminiResultText = response.text ?? "Maaf, diagnosis gagal mendapatkan respons.";

      final cleanedResult = _cleanResultText(geminiResultText);

      await _saveDetectionToRealtimeDB(
        method: "Gemini",
        label: cleanedResult,
        confidence: 1.0,
      );

      if (mounted) {
        await Navigator.of(context).push(
          MaterialPageRoute(
            builder: (context) => HasilPage(
              result: DetectionResult(
                rawGeminiOutput: geminiResultText,
                method: "Gemini",
              ),
            ),
          ),
        );
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text("Error Deteksi AI Gemini: $e")),
        );
      }
    } finally {
      if (mounted) {
        setState(() {
          _isAnalyzing = false;
          _image = null;
        });
      }
    }
  }

  /// Deteksi CNN dengan OOD Detection yang diimprove
  Future<void> _performDetectionCNN() async {
    if (_image == null || _isAnalyzing || !_isTfliteInitialized) return;

    setState(() => _isAnalyzing = true);

    try {
      // Panggil classifyMelon dari ModelService
      final result = await _modelService.classifyMelon(_image!);

      if (result['success'] == true) {
        final data = result['data'];
        final String label = data['label'];
        final double confidence = data['confidence'];
        
        // Ambil semua probabilitas untuk OOD detection
        final List<double> allPredictions = List<double>.from(data['allPredictions'] ?? []);
        final List<String> allLabels = List<String>.from(data['allLabels'] ?? []);

        // Hitung top gap (selisih antara top 1 dan top 2)
        double topGap = 0.0;
        if (allPredictions.length >= 2) {
          final sortedPreds = List<double>.from(allPredictions)..sort((a, b) => b.compareTo(a));
          topGap = sortedPreds[0] - sortedPreds[1];
        }

        // Lakukan OOD Detection
        final oodResult = _isOutOfDistribution(allPredictions, confidence, topGap);
        final bool isOOD = oodResult['isOOD'];
        final String? oodReason = oodResult['reason'];
        final double entropy = oodResult['entropy'];

        String formattedCnnOutput;

        if (isOOD) {
          // === GAMBAR DITOLAK (OUT-OF-DISTRIBUTION) ===
          formattedCnnOutput = """
======================================================================
⚠️  PERINGATAN: GAMBAR DITOLAK (OUT-OF-DISTRIBUTION)
======================================================================

📊 ANALISIS MODEL:
   • Top Confidence: ${(confidence * 100).toStringAsFixed(2)}%
   • Gap to 2nd: ${(topGap * 100).toStringAsFixed(2)}%
   • Entropy: ${entropy.toStringAsFixed(3)} (lower = more certain)

❌ Alasan Penolakan:
   $oodReason

💡 Kemungkinan Penyebab:
   • Bukan gambar daun melon
   • Gambar terlalu blur atau gelap
   • Objek dalam gambar tidak sesuai dengan training data
   • Background terlalu dominan

🔧 Saran Perbaikan:
   • Pastikan gambar adalah DAUN MELON yang jelas
   • Ambil foto dengan pencahayaan baik
   • Fokus pada daun (tidak blur)
   • Hindari background yang ramai

📍 Prediksi Terbaik (TIDAK RELIABEL):
   $label - ${(confidence * 100).toStringAsFixed(2)}%

⚠️  JANGAN GUNAKAN PREDIKSI INI UNTUK KEPUTUSAN PENTING!

📈 Distribusi Probabilitas:
""";

          // Tambahkan distribusi probabilitas
          final sortedIndices = List.generate(allPredictions.length, (i) => i)
            ..sort((a, b) => allPredictions[b].compareTo(allPredictions[a]));

          for (var idx in sortedIndices) {
            final conf = allPredictions[idx];
            final barLength = (conf * 50).round();
            final bar = "█" * barLength + "░" * (50 - barLength);
            final marker = idx == sortedIndices[0] ? "👈" : "  ";
            formattedCnnOutput += "\n  ${allLabels[idx].padRight(20)} [$bar] ${(conf * 100).toStringAsFixed(2)}% $marker";
          }

          formattedCnnOutput += "\n======================================================================";

          // Simpan ke database dengan flag OOD
          await _saveDetectionToRealtimeDB(
            method: "CNN_OOD_REJECTED",
            label: "REJECTED: $oodReason",
            confidence: confidence,
          );

        } else {
          // === PREDIKSI VALID ===
          formattedCnnOutput = """
======================================================================
✅ PREDIKSI VALID - Model Yakin dengan Hasilnya
======================================================================

📊 ANALISIS MODEL:
   • Top Confidence: ${(confidence * 100).toStringAsFixed(2)}%
   • Gap to 2nd: ${(topGap * 100).toStringAsFixed(2)}%
   • Entropy: ${entropy.toStringAsFixed(3)} (lower = more certain)

🎯 Hasil Prediksi:
   Kelas: $label
   Confidence: ${(confidence * 100).toStringAsFixed(2)}%
   Status: ✅ Terpercaya

📈 Distribusi Probabilitas:
""";

          // Tambahkan distribusi probabilitas
          final sortedIndices = List.generate(allPredictions.length, (i) => i)
            ..sort((a, b) => allPredictions[b].compareTo(allPredictions[a]));

          for (var idx in sortedIndices) {
            final conf = allPredictions[idx];
            final barLength = (conf * 50).round();
            final bar = "█" * barLength + "░" * (50 - barLength);
            final marker = idx == sortedIndices[0] ? "👈" : "  ";
            formattedCnnOutput += "\n  ${allLabels[idx].padRight(20)} [$bar] ${(conf * 100).toStringAsFixed(2)}% $marker";
          }

          formattedCnnOutput += "\n\nCatatan:";
          formattedCnnOutput += "\n- Model menggunakan MobileNetV2 (TFLite)";
          formattedCnnOutput += "\n- Deteksi offline tanpa koneksi internet";
          formattedCnnOutput += "\n======================================================================";

          // Simpan ke database
          await _saveDetectionToRealtimeDB(
            method: "CNN",
            label: label,
            confidence: confidence,
          );
        }

        if (mounted) {
          await Navigator.of(context).push(
            MaterialPageRoute(
              builder: (context) => HasilPage(
                result: DetectionResult(
                  rawGeminiOutput: formattedCnnOutput,
                  method: isOOD ? "CNN_OOD_REJECTED" : "CNN",
                ),
              ),
            ),
          );
        }
      } else {
        throw Exception(result['error'] ?? 'Unknown error');
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text("Error Deteksi CNN: $e"),
            backgroundColor: Colors.red,
          ),
        );
      }
    } finally {
      if (mounted) {
        setState(() {
          _isAnalyzing = false;
          _image = null;
        });
      }
    }
  }

  Future<void> _saveDetectionToRealtimeDB({
    required String method,
    required String label,
    required double confidence,
  }) async {
    try {
      final user = FirebaseAuth.instance.currentUser;
      if (user == null) {
        print("⚠️ Tidak ada user yang login, data tidak disimpan");
        return;
      }

      final DatabaseReference dbRef = FirebaseDatabase.instance
          .ref("users/${user.uid}/detections")
          .push();

      await dbRef.set({
        'method': method,
        'label': label.length > 100 ? label.substring(0, 100) + '...' : label,
        'fullText': label,
        'confidence': confidence,
        'timestamp': DateTime.now().toIso8601String(),
      });

      print("✅ Hasil deteksi tersimpan lengkap di Realtime Database milik user: ${user.uid}");
    } catch (e) {
      print("❌ Gagal menyimpan ke Realtime Database: $e");
    }
  }

  Future<void> _takePhoto() async {
    if (!_isCameraInitialized || _cameraController == null || _cameraController!.value.isTakingPicture || _isAnalyzing) {
      return;
    }
    try {
      final XFile imageFile = await _cameraController!.takePicture();
      setState(() {
        _image = File(imageFile.path);
      });
    } catch (e) {
      print(e);
    }
  }

  Future<void> _pickFromGallery() async {
    if (_isAnalyzing) return;
    final pickedFile = await _picker.pickImage(source: ImageSource.gallery);
    if (pickedFile != null) {
      setState(() {
        _image = File(pickedFile.path);
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    const Color primaryColor = Color(0xFF064E3B);
    final w = MediaQuery.of(context).size.width;
    final circleSize = w * 0.55;

    if (_isAnalyzing) {
      return Scaffold(
        appBar: AppBar(
          backgroundColor: primaryColor,
          title: const Text("Detektor Daun Melon", style: TextStyle(color: Colors.white)),
        ),
        body: const Center(
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              CircularProgressIndicator(color: primaryColor),
              SizedBox(height: 16),
              Text("Menganalisis gambar...", style: TextStyle(fontSize: 16, color: primaryColor)),
            ],
          ),
        ),
      );
    }

    return Scaffold(
      appBar: AppBar(
        backgroundColor: primaryColor,
        title: const Text(
          "Detektor Daun Melon",
          style: TextStyle(color: Colors.white),
        ),
        iconTheme: const IconThemeData(color: Colors.white),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: [
            const SizedBox(height: 12),
            Text(
              "Deteksi penyakit daun melon secara cepat dengan AI.",
              style: TextStyle(
                fontSize: 14,
                color: Colors.grey[700],
              ),
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 24),
            Stack(
              alignment: Alignment.center,
              children: [
                if (_isCameraInitialized && _cameraController != null && _cameraController!.value.isInitialized)
                  ClipOval(
                    child: SizedBox(
                      width: circleSize,
                      height: circleSize,
                      child: FittedBox(
                        fit: BoxFit.cover,
                        child: SizedBox(
                          width: circleSize,
                          height: _cameraController!.value.aspectRatio != 0
                              ? circleSize / _cameraController!.value.aspectRatio
                              : circleSize,
                          child: CameraPreview(_cameraController!),
                        ),
                      ),
                    ),
                  )
                else
                  Container(
                    width: circleSize,
                    height: circleSize,
                    decoration: const BoxDecoration(
                      color: Colors.black87,
                      shape: BoxShape.circle,
                    ),
                    child: const Center(
                      child: Icon(Icons.camera_alt_rounded, size: 42, color: Colors.white),
                    ),
                  ),
                GestureDetector(
                  onTap: _takePhoto,
                  child: Container(
                    width: circleSize,
                    height: circleSize,
                    decoration: BoxDecoration(
                      color: primaryColor.withOpacity(0.4),
                      shape: BoxShape.circle,
                    ),
                    child: Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: const [
                        Icon(Icons.camera_alt_outlined, size: 48, color: Colors.white),
                        SizedBox(height: 8),
                        Text(
                          "Ambil Gambar",
                          style: TextStyle(
                              color: Colors.white, fontSize: 16, fontWeight: FontWeight.bold),
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 18),
            SizedBox(
              width: w * 0.7,
              child: OutlinedButton.icon(
                onPressed: _pickFromGallery,
                style: OutlinedButton.styleFrom(
                  side: const BorderSide(color: primaryColor),
                  padding: const EdgeInsets.symmetric(vertical: 12, horizontal: 16),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
                icon: const Icon(Icons.image, color: primaryColor),
                label: const Text(
                  "Unggah Dari Galeri",
                  style: TextStyle(color: primaryColor, fontSize: 15),
                ),
              ),
            ),
            const SizedBox(height: 28),
            if (_image != null) ...[
              const Text(
                "Gambar Terpilih:",
                style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16),
              ),
              const SizedBox(height: 10),
              ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Image.file(
                  _image!,
                  width: w * 0.8,
                  height: w * 0.8,
                  fit: BoxFit.cover,
                ),
              ),
              const SizedBox(height: 20),
              SizedBox(
                width: w * 0.7,
                child: ElevatedButton.icon(
                  onPressed: _performDetectionGemini,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: primaryColor,
                    padding: const EdgeInsets.symmetric(vertical: 12),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                  ),
                  icon: const Icon(Icons.psychology, color: Colors.white),
                  label: const Text(
                    "DETEKSI GEMINI (ONLINE)",
                    style: TextStyle(color: Colors.white, fontSize: 14, fontWeight: FontWeight.bold),
                  ),
                ),
              ),
              const SizedBox(height: 10),
              if (_isTfliteInitialized)
                SizedBox(
                  width: w * 0.7,
                  child: OutlinedButton.icon(
                    onPressed: _performDetectionCNN,
                    style: OutlinedButton.styleFrom(
                      side: const BorderSide(color: Colors.deepOrange),
                      padding: const EdgeInsets.symmetric(vertical: 12, horizontal: 16),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                    ),
                    icon: const Icon(Icons.speed_rounded, color: Colors.deepOrange),
                    label: const Text(
                      "KLASIFIKASI CNN (OFFLINE)",
                      style: TextStyle(color: Colors.deepOrange, fontSize: 14),
                    ),
                  ),
                )
              else
                const Padding(
                  padding: EdgeInsets.all(8.0),
                  child: Text("Model offline sedang dimuat...", style: TextStyle(color: Colors.grey)),
                ),
              const SizedBox(height: 28),
            ],
            _buildSectionTitle("Fitur Utama", primaryColor),
            const SizedBox(height: 8),
            _featureCard(Icons.auto_awesome, "Analisis Detail AI", "Dapatkan penjelasan lengkap dari Gemini AI."),
            _featureCard(Icons.shield_outlined, "OOD Detection", "Menolak gambar yang bukan daun melon secara otomatis."),
            _featureCard(Icons.healing, "Saran Perawatan", "Solusi dan tips pencegahan penyakit."),
            _featureCard(Icons.wifi_off, "Mode Offline Cepat", "Klasifikasi instan tanpa koneksi internet."),
            const SizedBox(height: 20),
            _buildSectionTitle("Tips Akurasi", primaryColor),
            const SizedBox(height: 8),
            const Text(
              "Pastikan gambar daun fokus, mendapat cahaya yang cukup, dan tidak blur untuk hasil deteksi terbaik.",
              style: TextStyle(fontSize: 14, color: Colors.black54),
              textAlign: TextAlign.center,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSectionTitle(String title, Color color) {
    return Align(
      alignment: Alignment.centerLeft,
      child: Text(
        title,
        style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold, color: color),
      ),
    );
  }

  Widget _featureCard(IconData icon, String title, String subtitle) {
    return Card(
      margin: const EdgeInsets.symmetric(vertical: 6),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      elevation: 2,
      child: ListTile(
        leading: CircleAvatar(
          backgroundColor: const Color(0xFF064E3B).withOpacity(0.1),
          child: Icon(icon, color: const Color(0xFF064E3B)),
        ),
        title: Text(title, style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 15)),
        subtitle: Text(subtitle, style: const TextStyle(fontSize: 13)),
      ),
    );
  }
}
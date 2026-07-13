import 'dart:async';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:math' as math;
import 'dart:ui_web' as ui_web;

import 'package:face_detection_tflite/face_detection_tflite.dart';
import 'package:flutter/material.dart';
import 'package:web/web.dart' as web;

import 'engine_settings.dart';
import 'segmentation_rendering.dart';

/// View types registered once per platform-view, mapped to the canvas that
/// should currently back them. Storing the live canvas (rather than capturing
/// it inside the factory closure) keeps revisited screens from rendering into
/// a disposed canvas.
final Map<String, web.HTMLCanvasElement> _activeCanvases = {};
final Set<String> _registeredViewTypes = {};
enum _LivenessStep { waitRight, waitLeft, waitCenter, done }
// ---- Liveness --------------------------------------------------------
_LivenessStep livenessStep = _LivenessStep.waitRight;
 const double _yawThreshold = 0.35;
 const double _centerTolerance = 0.15;

void onLivenessComplete() {}

double _estimateYaw(Face face) {
  final mesh = face.mesh;
  if (mesh == null || mesh.points.length < 455) return 0;
  final nose = mesh.points[1];
  final leftCheek = mesh.points[234];
  final rightCheek = mesh.points[454];
  final noseX = (nose.x as num).toDouble();
  final leftX = (leftCheek.x as num).toDouble();
  final rightX = (rightCheek.x as num).toDouble();
  final faceWidth = rightX - leftX;
  if (faceWidth == 0) return 0;
  return (noseX - (leftX + faceWidth / 2)) / faceWidth;
}

void _updateLiveness(Face face) {
  if (livenessStep == _LivenessStep.done) return;
  final yaw = _estimateYaw(face);
  switch (livenessStep) {
    case _LivenessStep.waitRight:
      if (yaw > _yawThreshold) {
        livenessStep = _LivenessStep.waitLeft;
        debugPrint('ghasem step right');
      }
    case _LivenessStep.waitLeft:
      if (yaw < -_yawThreshold) {
        livenessStep = _LivenessStep.waitCenter;
        debugPrint('ghasem step left');
      }
    case _LivenessStep.waitCenter:
      if (yaw.abs() < _centerTolerance) {
        livenessStep = _LivenessStep.done;
        debugPrint('ghasem step center');
        onLivenessComplete();
      }
    case _LivenessStep.done:
      break;
  }
}





enum FaceGuideStatus {
  noFace,
  tooFar,
  tooClose,
  outsideFrame,
  anotherPerson,
  good,
}

FaceGuideStatus _getFaceGuideStatus(Face face, Rect guideRect) {
  final box = face.boundingBox;

  // Check if face center is roughly within the oval
  final faceCenter = box.center;
  final ovalCenter = guideRect.center;

  // Normalize to oval space
  final dx = (faceCenter.x - ovalCenter.dx) / (guideRect.width / 2);
  final dy = (faceCenter.y - ovalCenter.dy) / (guideRect.height / 2);

  // Face size relative to oval (face should fill ~60-90% of oval)
  final faceToOvalWidthRatio = box.width / guideRect.width;
  final faceToOvalHeightRatio = box.height / guideRect.height;

  // Center check: face center must be inside the oval equation
  final isCentered = (dx * dx + dy * dy) <= 0.25; // within inner 50% of oval

  if (!isCentered) return FaceGuideStatus.outsideFrame;
  if (faceToOvalWidthRatio < 0.5 || faceToOvalHeightRatio < 0.5) return FaceGuideStatus.tooFar;
  if (faceToOvalWidthRatio > 1.1 || faceToOvalHeightRatio > 1.1) return FaceGuideStatus.tooClose;

  return FaceGuideStatus.good;
}


bool _isPointInsideOval(double px, double py, Rect ovalRect) {
  final double cx = ovalRect.center.dx;
  final double cy = ovalRect.center.dy;
  final double rx = ovalRect.width / 2;
  final double ry = ovalRect.height / 2;

  final double dx = px - cx;
  final double dy = py - cy;

  final double value = ((dx * dx) / (rx * rx)) + ((dy * dy) / (ry * ry));
  return value <= 1.0;
}

Color _statusColor(FaceGuideStatus status) {
  switch (status) {
    case FaceGuideStatus.good:
      return const Color(0xFF22C55E); // Green
    case FaceGuideStatus.noFace:
    case FaceGuideStatus.tooFar:
    case FaceGuideStatus.tooClose:
    case FaceGuideStatus.anotherPerson:
    case FaceGuideStatus.outsideFrame:
      return const Color(0xFFEF4444); // Red
  }
}

String _statusMessage(FaceGuideStatus status) {
  switch (status) {
    case FaceGuideStatus.noFace:
      return 'Please position your face in the frame';
    case FaceGuideStatus.tooFar:
      return 'Please come closer';
    case FaceGuideStatus.tooClose:
      return 'Please move farther';
    case FaceGuideStatus.outsideFrame:
      return 'Please put your face inside the frame';
    case FaceGuideStatus.good:
      return 'Perfect position';
    case FaceGuideStatus.anotherPerson:
      return 'have another person';
  }
}

mixin DetectionOverlayMixin<T extends StatefulWidget> on State<T> {
// ---- Detector --------------------------------------------------------
  FaceDetector? detector;
  bool isModelReady = false;

// ---- Video + canvas --------------------------------------------------
  web.HTMLVideoElement? video;
  web.HTMLCanvasElement? displayCanvas;
  bool supportsRvfc = false;

// ---- Detection settings ---------------------------------------------
  FaceDetectionMode mode = FaceDetectionMode.full;
  FaceDetectionModel model = FaceDetectionModel.backCamera;

// ---- Display toggles -------------------------------------------------
  bool showBoundingBoxes = true;
  bool showMesh = true;
  bool showLandmarks = true;
  bool showIrises = true;
  bool showEyeContours = true;
  bool showEyeMesh = false;
  bool showClassification = true;

// ---- Colors / sizes --------------------------------------------------
  final double bboxThickness = 2.0;
  final double landmarkSize = 3.0;
  final double meshSize = 1.0;
  final double eyeMeshSize = 0.6;

// ---- Segmentation ----------------------------------------------------
  bool showSegmentation = false;
  SegmentationModel segmentationModel = SegmentationModel.general;
  bool showVirtualBackground = false;
  Color maskColor = const Color(0x8800FF00);
  double segmentationThreshold = 0.5;
  final web.HTMLCanvasElement maskScratch = web.HTMLCanvasElement();
  final web.HTMLCanvasElement personScratch = web.HTMLCanvasElement();

// ---- Inference engine ------------------------------------------------
  EngineSettings engine = const EngineSettings();

// ---- Loop / FPS ------------------------------------------------------
  bool busy = false;
  bool disposed = false;
  int rafHandle = 0;
  final FpsCounter fpsCounter = FpsCounter();
  double fps = 0;
  int lastDetectionMs = 0;
  int detectedFaces = 0;

// ---- Hooks the host screen must provide ------------------------------

  /// Unique platform-view type for this screen's canvas.
  String get viewType;

  /// Whether the detection loop should keep scheduling frames. Camera: the
  /// stream is running. Video file: the element is playing.
  bool get loopActive;

  /// Re-create the detector after a setting that requires a fresh instance
  /// (model / segmentation / LiteRT) changes, preserving playback state.
  Future<void> restartDetector();

  /// Called once the detector finishes loading. [backend] is the active
  /// accelerator string (e.g. `webgpu`, `wasm`, `tflite-js`).
  void onDetectorReady(String backend);

  /// Called if detector creation throws.
  void onDetectorError(Object error);

// ---- Setup -----------------------------------------------------------

  /// Creates the backing canvas and registers it as a platform view. Call
  /// from the host screen's `initState`.
  void registerCanvas() {
    displayCanvas = web.HTMLCanvasElement()
      ..style.width = '100%'
      ..style.height = '100%'
      ..style.objectFit = 'contain'
      ..style.backgroundColor = '#000';
    _activeCanvases[viewType] = displayCanvas!;
    if (_registeredViewTypes.add(viewType)) {
      ui_web.platformViewRegistry.registerViewFactory(
        viewType,
            (int _) => _activeCanvases[viewType]!,
      );
    }
  }

  bool videoPrototypeHasRvfc() {
    try {
      final dynamic ctor = globalContext['HTMLVideoElement'];
      if (ctor == null) return false;
      final proto = (ctor as JSObject)['prototype'];
      if (proto == null) return false;
      return (proto as JSObject).has('requestVideoFrameCallback');
    } catch (_) {
      return false;
    }
  }

  Future<void> waitForMetadata(web.HTMLVideoElement v) async {
    if (v.videoWidth > 0 && v.videoHeight > 0) return;
    final completer = Completer<void>();
    void handler(web.Event _) {
      if (!completer.isCompleted) completer.complete();
    }

    final handlerJs = handler.toJS;
    v.addEventListener('loadedmetadata', handlerJs);
    try {
      await completer.future.timeout(const Duration(seconds: 5));
    } finally {
      v.removeEventListener('loadedmetadata', handlerJs);
    }
  }

  String get activeAccelerator =>
      (detector as dynamic)?.activeAccelerator as String? ?? '?';

  int _lastTitleUpdateMs = 0;

  /// Mirrors backend + FPS into the page title so automated runs (and
  /// curious users) can read the pipeline state without a DOM inspector.
  void updateStatusTitle({double? fps}) {
    final int now = DateTime
        .now()
        .millisecondsSinceEpoch;
    if (fps != null && now - _lastTitleUpdateMs < 1000) return;
    _lastTitleUpdateMs = now;
    final String backend =
    activeAccelerator == '?' ? 'tflite-js' : activeAccelerator;
    web.document.title = fps == null
        ? 'fdt demo · $backend'
        : 'fdt demo · $backend · ${fps.toStringAsFixed(0)} fps';
  }

// ---- Detector lifecycle ---------------------------------------------

  Future<void> initializeDetector() async {
    try {
      detector = await FaceDetector.create(
        model: model,
        useCompiledModel: engine.useCompiledModel,
        liteRtAccelerator: engine.accelerator,
        strictWebGpu: engine.strictWebGpu,
        precision: engine.precision,
        withSegmentation: showSegmentation,
        segmentationConfig: SegmentationConfig(model: segmentationModel),
      );
      if (!mounted) {
        await detector?.dispose();
        detector = null;
        return;
      }
      isModelReady = true;
      updateStatusTitle();
      onDetectorReady(
          activeAccelerator == '?' ? 'tflite-js' : activeAccelerator);
    } catch (e) {
      if (!mounted) return;
      onDetectorError(e);
    }
  }

  Future<void> disposeDetector() async {
    final d = detector;
    detector = null;
    isModelReady = false;
    await d?.dispose();
  }

// ---- Detection loop --------------------------------------------------

  void scheduleFrame() {
    if (video == null || disposed || !loopActive) return;
    if (supportsRvfc) {
      try {
// ignore: avoid_dynamic_calls
        (video! as dynamic).requestVideoFrameCallback(
          ((double now, JSObject metadata) {
            onFrame();
          }).toJS,
        );
        return;
      } catch (_) {
// Fall through to rAF.
      }
    }
    rafHandle = web.window.requestAnimationFrame(
      ((double _) => onFrame()).toJS,
    );
  }

  void onFrame() {
    if (disposed || !loopActive) return;
    runDetection().whenComplete(() {
      if (loopActive) scheduleFrame();
    });
  }

  Future<void> runDetection() async {
    if (busy || detector == null || video == null) return;
    if (video!.videoWidth == 0 || video!.videoHeight == 0) return;
    busy = true;
    try {
      final sw = Stopwatch()
        ..start();
      final faces = await detector!.detectFacesFromVideo(video!, mode: mode);
      SegmentationMask? mask;
      if (showSegmentation && detector!.isSegmentationReady) {
        mask = await detector!.getSegmentationMaskFromVideo(video!);
      }
      sw.stop();
      draw(faces, mask);
      fpsCounter.tick();
      if (mounted) {
        setState(() {
          fps = fpsCounter.fps.toDouble();
          lastDetectionMs = sw.elapsedMilliseconds;
          detectedFaces = faces.length;
        });
        updateStatusTitle(fps: fpsCounter.fps.toDouble());
      }
    } catch (_) {
// Swallow per-frame errors (e.g. video not ready) to avoid stopping the
// loop.
    } finally {
      busy = false;
    }
  }

  void stopLoop() {
    if (rafHandle != 0) {
      web.window.cancelAnimationFrame(rafHandle);
      rafHandle = 0;
    }
  }

  void _drawGuideOval(web.CanvasRenderingContext2D ctx,
      Rect rect,
      Color color,) {
    ctx
      ..beginPath()
      ..strokeStyle = cssColor(color).toJS
      ..lineWidth = 4;

    ctx.ellipse(
      rect.center.dx,
      // center x
      rect.center.dy,
      // center y
      rect.width / 2,
      // radius x
      rect.height / 2,
      // radius y
      0,
      // rotation
      0,
      // start angle
      2 * math.pi, // end angle
    );

    ctx.stroke();
  }

// ---- Drawing ---------------------------------------------------------

  void draw(List<Face> faces, SegmentationMask? mask) {
    final canvas = displayCanvas;
    final v = video;
    if (canvas == null || v == null) return;

    final ctx = canvas.getContext('2d') as web.CanvasRenderingContext2D;
    final int w = v.videoWidth;
    final int h = v.videoHeight;
    if (w == 0 || h == 0) return;

    if (showVirtualBackground && mask != null) {
      drawVirtualBackground(
        ctx: ctx,
        scratch: maskScratch,
        composite: personScratch,
        frame: v,
        mask: mask,
        destWidth: w,
        destHeight: h,
      );
    } else {
      ctx.drawImage(v, 0, 0, w, h);
      if (mask != null) {
        drawSegmentationOverlay(
          ctx: ctx,
          scratch: maskScratch,
          mask: mask,
          destWidth: w,
          destHeight: h,
          maskColor: maskColor,
          threshold: segmentationThreshold,
          showAllClasses: segmentationModel == SegmentationModel.multiclass,
          mirrored: canvas.style.transform.contains('scaleX(-1)'),
        );
      }
    }

    final guideRect = _buildGuideOvalRect(w.toDouble(), h.toDouble());

// Determine the overall status of the current frame
    FaceGuideStatus status = FaceGuideStatus.noFace;
    if (faces.isNotEmpty) {
      if (faces.length > 1) {
        status = FaceGuideStatus.anotherPerson;
      } else {
        status = _getFaceGuideStatus(faces.first, guideRect);
      }
    }

    final guideColor = _statusColor(status);

// Draw the main guide oval
    _drawGuideOval(ctx, guideRect, guideColor);

// Draw detected face bounding boxes with status color mapping
    for (final face in faces) {
      final faceStatus = _getFaceGuideStatus(face, guideRect);
      _updateLiveness(face);
      final faceColor = _statusColor(faceStatus);
      // drawFace(ctx, face, overrideColor: faceColor);
    }

// Safely un-mirror and write text onto the mirrored canvas
    final bool isMirrored = canvas.style.transform.contains('scaleX(-1)');

    _drawStatusText(
      ctx,
      _statusMessage(status),
      w / 2,
      guideRect.bottom + 40,
      guideColor,
      w.toDouble(),
      isMirrored,
    );
  }

  Rect _buildGuideOvalRect(double width, double height) {
    final bool isPortrait = height > width;
    return Rect.fromCenter(
        center: Offset(width / 2, height / 2),
        width: width * (isPortrait ? 0.52 : 0.36),
        height: height * (isPortrait ? 0.55 : 0.62),);
  }

  void _drawStatusText(web.CanvasRenderingContext2D ctx,
      String text,
      double x,
      double y,
      Color color,
      double canvasWidth,
      bool isMirrored,) {
    ctx.save();
//     if (isMirrored) {
// // Counteract CSS mirroring transform by translation and reverse-scaling on Canvas level
//       ctx.translate(canvasWidth, 0);
//       ctx.scale(-1, 1);
//     }
//
//     ctx
//       ..font = 'bold 24px Arial'
//       ..fillStyle = cssColor(color).toJS
//       ..textAlign = 'center'
//       ..fillText(text, x, y);
   // print("ghasem state : $text");

    ctx.restore();
  }

  void drawFace(web.CanvasRenderingContext2D ctx,
      Face face, {
        Color? overrideColor,
      }) {
    if (!showBoundingBoxes) return;

    final rect = face.boundingBox;
    ctx
      ..strokeStyle = cssColor(overrideColor ?? Colors.green).toJS
      ..lineWidth = bboxThickness
      ..strokeRect(
        (rect.left as num).toDouble(),
        (rect.top as num).toDouble(),
        (rect.width as num).toDouble(),
        (rect.height as num).toDouble(),
      );
  }

  String cssColor(Color c) {
    final r = (c.r * 255).round();
    final g = (c.g * 255).round();
    final b = (c.b * 255).round();
    return 'rgb($r,$g,$b)';
  }

// ---- Shared settings sheet ------------------------------------------

  void showDetectionSettings() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (ctx) =>
          StatefulBuilder(
            builder: (ctx, setSheet) {
              void both(VoidCallback fn) {
                fn();
                setState(() {});
                setSheet(() {});
              }

              return ListView(
                padding: const EdgeInsets.all(16),
                children: [
                  const Text(
                    'Detection',
                    style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16),
                  ),
                  Wrap(
                    spacing: 6,
                    children: [
                      const Text('Mode:'),
                      for (final m in FaceDetectionMode.values)
                        ChoiceChip(
                          label: Text(m.name),
                          selected: mode == m,
                          onSelected: (_) => both(() => mode = m),
                        ),
                    ],
                  ),
                  Wrap(
                    spacing: 6,
                    children: [
                      const Text('Model:'),
                      for (final m in FaceDetectionModel.values)
                        ChoiceChip(
                          label: Text(m.name),
                          selected: model == m,
                          onSelected: (_) async {
                            both(() => model = m);
                            await restartDetector();
                          },
                        ),
                    ],
                  ),
                  const Divider(),
                  const Text(
                    'Display',
                    style: TextStyle(fontWeight: FontWeight.bold),
                  ),
                  CheckboxListTile(
                    dense: true,
                    title: const Text('Bounding boxes'),
                    value: showBoundingBoxes,
                    onChanged: (v) => both(() => showBoundingBoxes = v ?? true),
                  ),
                  CheckboxListTile(
                    dense: true,
                    title: const Text('Face mesh'),
                    value: showMesh,
                    onChanged: (v) => both(() => showMesh = v ?? true),
                  ),
                  CheckboxListTile(
                    dense: true,
                    title: const Text('Landmarks'),
                    value: showLandmarks,
                    onChanged: (v) => both(() => showLandmarks = v ?? true),
                  ),
                  CheckboxListTile(
                    dense: true,
                    title: const Text('Irises'),
                    value: showIrises,
                    onChanged: (v) => both(() => showIrises = v ?? true),
                  ),
                  CheckboxListTile(
                    dense: true,
                    title: const Text('Eye contours'),
                    value: showEyeContours,
                    onChanged: (v) => both(() => showEyeContours = v ?? true),
                  ),
                  CheckboxListTile(
                    dense: true,
                    title: const Text('Eye mesh'),
                    value: showEyeMesh,
                    onChanged: (v) => both(() => showEyeMesh = v ?? false),
                  ),
                  SwitchListTile(
                    dense: true,
                    title: const Text('Smile & eye-open'),
                    value: showClassification,
                    onChanged: (v) => both(() => showClassification = v),
                  ),
                  const Divider(),
                  SwitchListTile(
                    dense: true,
                    title: const Text('Segmentation'),
                    value: showSegmentation,
                    onChanged: (v) async {
                      both(() => showSegmentation = v);
                      await restartDetector();
                    },
                  ),
                  if (showSegmentation) ...[
                    Wrap(
                      spacing: 6,
                      children: [
                        const Text('Model:'),
                        for (final m in SegmentationModel.values)
                          ChoiceChip(
                            label: Text(m.name),
                            selected: segmentationModel == m,
                            onSelected: (_) async {
                              both(() => segmentationModel = m);
                              await restartDetector();
                            },
                          ),
                      ],
                    ),
                    SwitchListTile(
                      dense: true,
                      title: const Text('Virtual background'),
                      value: showVirtualBackground,
                      onChanged: (v) => both(() => showVirtualBackground = v),
                    ),
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 4),
                      child: Row(
                        children: [
                          const SizedBox(width: 100, child: Text('Threshold')),
                          Expanded(
                            child: Slider(
                              value: segmentationThreshold,
                              onChanged: (v) =>
                                  both(() => segmentationThreshold = v),
                            ),
                          ),
                          Text(segmentationThreshold.toStringAsFixed(2)),
                        ],
                      ),
                    ),
                    Wrap(
                      spacing: 6,
                      children: [
                        const Text('Mask color:'),
                        for (final c in const <Color>[
                          Color(0x8800FF00),
                          Color(0x88FF0000),
                          Color(0x880000FF),
                          Color(0x88FFFF00),
                          Color(0x88FF00FF),
                          Color(0x8800FFFF),
                        ])
                          GestureDetector(
                            onTap: () => both(() => maskColor = c),
                            child: Container(
                              margin: const EdgeInsets.only(right: 4),
                              width: 22,
                              height: 22,
                              decoration: BoxDecoration(
                                color: c,
                                border: Border.all(
                                  color: maskColor.toARGB32() == c.toARGB32()
                                      ? Colors.black
                                      : Colors.transparent,
                                  width: 2,
                                ),
                              ),
                            ),
                          ),
                      ],
                    ),
                  ],
                  const Divider(),
                  EngineSettingsControls(
                    settings: engine,
                    onChanged: (s) async {
                      both(() => engine = s);
                      await restartDetector();
                    },
                  ),
                  const SizedBox(height: 24),
                ],
              );
            },
          ),
    );
  }
}

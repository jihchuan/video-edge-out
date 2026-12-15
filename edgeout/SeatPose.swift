import CoreVideo
import Foundation
import Vision

struct Failure: Error, CustomStringConvertible {
    let description: String

    init(_ message: String) {
        description = message
    }
}

func straightLeg(
    _ pose: VNHumanBodyPoseObservation,
    _ neck: VNRecognizedPoint,
    _ names: (
        VNHumanBodyPoseObservation.JointName,
        VNHumanBodyPoseObservation.JointName,
        VNHumanBodyPoseObservation.JointName
    ),
    aspect: Double
) -> Bool {
    guard let hip = try? pose.recognizedPoint(names.0),
          let knee = try? pose.recognizedPoint(names.1),
          let ankle = try? pose.recognizedPoint(names.2),
          min(hip.confidence, knee.confidence, ankle.confidence) >= 0.35 else {
        return false
    }
    let torso = neck.y - hip.y
    let thigh = hip.y - knee.y
    let shin = knee.y - ankle.y
    return torso > 0.08 && thigh > torso * 0.48 && shin > torso * 0.48
        && abs(knee.x - hip.x) * aspect < thigh * 0.50
        && abs(ankle.x - knee.x) * aspect < shin * 0.50
}

func readFrame(_ buffer: CVPixelBuffer, width: Int, height: Int) throws -> Bool {
    guard CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess else {
        throw Failure("Input buffer unavailable")
    }
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let base = CVPixelBufferGetBaseAddress(buffer) else {
        throw Failure("Input buffer is empty")
    }
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    for row in 0..<height {
        let count = fread(base + row * stride, 1, width * 4, stdin)
        if count == 0 && row == 0 && feof(stdin) != 0 {
            return false
        }
        guard count == width * 4 else {
            throw Failure("Truncated BGRA frame")
        }
    }
    return true
}

func run() throws {
    let arguments = CommandLine.arguments
    guard arguments.count == 3,
          let width = Int(arguments[1]), let height = Int(arguments[2]),
          width > 0, height > 0 else {
        throw Failure("Expected positive width and height")
    }

    let request = VNDetectHumanBodyPoseRequest()
    let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
    let aspect = Double(width) / Double(height)

    while try autoreleasepool(invoking: { () throws -> Bool in
        var buffer: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, attributes, &buffer)
                == kCVReturnSuccess, let image = buffer else {
            throw Failure("Could not allocate a body pose input frame")
        }
        guard try readFrame(image, width: width, height: height) else {
            return false
        }

        let handler = VNImageRequestHandler(cvPixelBuffer: image, orientation: .up)
        try handler.perform([request])
        // A frame with multiple people cannot establish which one touches the seat.
        guard let poses = request.results, poses.count == 1, let pose = poses.first,
              let neck = try? pose.recognizedPoint(.neck), neck.confidence >= 0.40 else {
            print("0")
            return true
        }
        let upright = straightLeg(pose, neck, (.leftHip, .leftKnee, .leftAnkle), aspect: aspect)
            && straightLeg(pose, neck, (.rightHip, .rightKnee, .rightAnkle), aspect: aspect)
        print(upright ? "1" : "0")
        return true
    }) {}

    guard fflush(stdout) == 0 else {
        throw Failure("Could not write the body pose result")
    }
}

do {
    try run()
} catch {
    fputs("Pose error: \(error)\n", stderr)
    exit(1)
}

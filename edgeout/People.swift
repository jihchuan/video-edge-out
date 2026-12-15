import CoreVideo
import Foundation
import Vision

struct Failure: Error, CustomStringConvertible {
    let description: String

    init(_ message: String) {
        description = message
    }
}

func readFrame(_ frame: CVPixelBuffer, width: Int, height: Int) throws -> Bool {
    guard CVPixelBufferLockBaseAddress(frame, []) == kCVReturnSuccess else {
        throw Failure("Input buffer unavailable")
    }
    defer { CVPixelBufferUnlockBaseAddress(frame, []) }
    guard let base = CVPixelBufferGetBaseAddress(frame) else {
        throw Failure("Input buffer is empty")
    }
    let stride = CVPixelBufferGetBytesPerRow(frame)
    let bytes = width * 4
    for row in 0..<height {
        let count = fread(base + row * stride, 1, bytes, stdin)
        if count == 0 && row == 0 && feof(stdin) != 0 {
            return false
        }
        guard count == bytes else {
            throw Failure("Truncated BGRA frame")
        }
    }
    return true
}

func writePersonMask(_ alpha: CVPixelBuffer) throws {
    let width = CVPixelBufferGetWidth(alpha)
    let height = CVPixelBufferGetHeight(alpha)
    guard CVPixelBufferGetPixelFormatType(alpha) == kCVPixelFormatType_OneComponent8,
          CVPixelBufferLockBaseAddress(alpha, .readOnly) == kCVReturnSuccess else {
        throw Failure("Unexpected person mask format")
    }
    defer { CVPixelBufferUnlockBaseAddress(alpha, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(alpha) else {
        throw Failure("Person mask is empty")
    }
    guard fputs("P5\n\(width) \(height)\n255\n", stdout) >= 0 else {
        throw Failure("Could not write the mask header")
    }
    let stride = CVPixelBufferGetBytesPerRow(alpha)
    for row in 0..<height {
        guard fwrite(base + row * stride, 1, width, stdout) == width else {
            throw Failure("Could not write the person mask")
        }
    }
}

@available(macOS 14.0, *)
func writeInstanceMask(
    _ frame: CVPixelBuffer,
    request: VNGenerateForegroundInstanceMaskRequest,
    width: Int,
    height: Int
) throws {
    let handler = VNImageRequestHandler(cvPixelBuffer: frame, orientation: .up)
    try handler.perform([request])
    guard let result = request.results?.first, !result.allInstances.isEmpty else {
        let zeros = [UInt8](repeating: 0, count: width * height)
        guard fwrite(zeros, 1, zeros.count, stdout) == zeros.count else {
            throw Failure("Could not write the empty instance mask")
        }
        return
    }
    let mask = try result.generateScaledMaskForImage(forInstances: result.allInstances, from: handler)
    guard CVPixelBufferGetPixelFormatType(mask) == kCVPixelFormatType_OneComponent32Float,
          CVPixelBufferGetWidth(mask) == width,
          CVPixelBufferGetHeight(mask) == height,
          CVPixelBufferLockBaseAddress(mask, .readOnly) == kCVReturnSuccess else {
        throw Failure("Unexpected instance mask format")
    }
    defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(mask) else {
        throw Failure("Instance mask is empty")
    }
    let stride = CVPixelBufferGetBytesPerRow(mask)
    var line = [UInt8](repeating: 0, count: width)
    for row in 0..<height {
        let values = (base + row * stride).assumingMemoryBound(to: Float.self)
        for column in 0..<width {
            let value = values[column]
            line[column] = value.isFinite ? UInt8(clamping: Int(value * 255 + 0.5)) : 0
        }
        guard fwrite(&line, 1, width, stdout) == width else {
            throw Failure("Could not write the instance mask")
        }
    }
}

@available(macOS 14.0, *)
func run() throws {
    let arguments = CommandLine.arguments
    let instances = arguments.count == 4 && arguments[3] == "--objects"
    guard arguments.count == (instances ? 4 : 3),
          let width = Int(arguments[1]), let height = Int(arguments[2]),
          width > 0, height > 0 else {
        throw Failure("Expected positive width and height, optionally followed by --objects")
    }

    let objects = instances ? VNGenerateForegroundInstanceMaskRequest() : nil
    let person = VNGeneratePersonSegmentationRequest()
    person.qualityLevel = .accurate
    person.outputPixelFormat = kCVPixelFormatType_OneComponent8
    let sequence = VNSequenceRequestHandler()
    let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
    var frames = 0

    while try autoreleasepool(invoking: { () throws -> Bool in
        var buffer: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, attributes, &buffer)
                == kCVReturnSuccess, let frame = buffer else {
            throw Failure("Could not allocate an input frame")
        }
        guard try readFrame(frame, width: width, height: height) else {
            return false
        }
        if let objects {
            try writeInstanceMask(frame, request: objects, width: width, height: height)
        } else {
            try sequence.perform([person], on: frame, orientation: .up)
            guard let mask = person.results?.first?.pixelBuffer else {
                throw Failure("Vision did not return a person mask")
            }
            try writePersonMask(mask)
        }
        return true
    }) {
        frames += 1
    }

    guard frames > 0, fflush(stdout) == 0 else {
        throw Failure("The input or mask output was incomplete")
    }
}

do {
    guard #available(macOS 14.0, *) else {
        throw Failure("Apple Vision segmentation requires macOS 14 or newer")
    }
    try run()
} catch {
    fputs("Matte error: \(error)\n", stderr)
    exit(1)
}

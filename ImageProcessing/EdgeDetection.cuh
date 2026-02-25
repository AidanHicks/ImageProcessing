#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include "Helper.h"
#include <vector>
#include <chrono>
using namespace std;
using namespace std::chrono;
using namespace cv;

__global__ void EdgeDetectKernel(const unsigned char* input, unsigned char* output, int width, int height, int step);
Mat RunEdgeDetectionKernel(Mat img, Mat edgeImage, int timingBlocks, int timingsPerBlock);
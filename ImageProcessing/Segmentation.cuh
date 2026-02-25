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

__global__ void BaseSegmentationKernel(const unsigned char* input, uchar3* output, int width, int height, int step);
Mat RunSegmentationKernel(Mat img, int timingBlocks, int timingsPerBlock);
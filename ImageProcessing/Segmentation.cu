#include "Segmentation.cuh"
#include <opencv2/opencv.hpp>

__global__ void BaseSegmentationKernel(const unsigned char* input, uchar3* output, int width, int height, int step)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * step + x;

    //1. Threshold
    unsigned char pixel = input[idx];
    unsigned char val = (pixel > 40) ? 255 : 0;

    //2. 7x7 Dilation (2 iters)
    for (int iter = 0; iter < 2; iter++)
    {
        unsigned char maxVal = 0;

        for (int ky = -3; ky <= 3; ky++)
        {
            for (int kx = -3; kx <= 3; kx++)
            {
                int nx = x + kx;
                int ny = y + ky;

                if (nx >= 0 && ny >= 0 && nx < width && ny < height)
                {
                    int nIdx = ny * step + nx;
                    if (input[nIdx] > maxVal)
                        maxVal = input[nIdx];
                }
            }
        }

        val = maxVal;
    }

    //3. Invert
    val = 255 - val;

    //4. Border flood suppression (approximate flood fill: remove border-connected pixels
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1)
        val = 0;

    //5. 9x9 Morphological Close (dilate then erode)

    // Dilate
    unsigned char dilated = 0;
    for (int ky = -4; ky <= 4; ky++)
    {
        for (int kx = -4; kx <= 4; kx++)
        {
            int nx = x + kx;
            int ny = y + ky;

            if (nx >= 0 && ny >= 0 && nx < width && ny < height)
            {
                int nIdx = ny * step + nx;
                if (val > dilated)
                    dilated = val;
            }
        }
    }

    // Erode
    unsigned char eroded = 255;
    for (int ky = -4; ky <= 4; ky++)
    {
        for (int kx = -4; kx <= 4; kx++)
        {
            int nx = x + kx;
            int ny = y + ky;

            if (nx >= 0 && ny >= 0 && nx < width && ny < height)
            {
                int nIdx = ny * step + nx;
                if (dilated < eroded)
                    eroded = dilated;
            }
        }
    }

    //6. Semantic Coloring
    if (eroded > 0)
        output[y * width + x] = make_uchar3(0, 0, 255);   // red
    else
        output[y * width + x] = make_uchar3(0, 255, 0);   // green
}

Mat RunSegmentationKernel(Mat img, int timingBlocks, int timingsPerBlock)
{
    cout << "CUDA Segmentation begin...\n";

    int width = img.cols;
    int height = img.rows;
    int step = img.step;

    unsigned char* d_input;
    uchar3* d_output;

    cudaMalloc(&d_input, height * step);
    cudaMalloc(&d_output, width * height * sizeof(uchar3));

    cudaMemcpy(d_input, img.data, height * step, cudaMemcpyHostToDevice);

    dim3 blockSize(16, 16);
    dim3 gridSize((width + 15) / 16, (height + 15) / 16);

    vector<long> timings;

    for (int i = 0; i < timingBlocks; i++)
    {
        long blockTotalTime = 0;

        for (int j = 0; j < timingsPerBlock; j++)
        {
            auto start = high_resolution_clock::now();

            BaseSegmentationKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height, step);

            cudaDeviceSynchronize();

            auto end = high_resolution_clock::now();
            auto duration = duration_cast<microseconds>(end - start).count();

            blockTotalTime += duration;
        }

        double blockAvg = blockTotalTime / timingsPerBlock;
        timings.push_back(blockAvg);
        Helper::PrintCompletedBlock(i, timingsPerBlock, blockTotalTime);
    }

    Helper::SaveCSV(timings, "\\Segmentation\\CUDASegmentationTimings");
    Helper::PrintAverageAcrossBlocks(timings, timingBlocks);

    Mat output(height, width, CV_8UC3);
    cudaMemcpy(output.data, d_output, width * height * sizeof(uchar3), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);

    return output;
}
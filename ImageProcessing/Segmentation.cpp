#include "Segmentation.h"

Mat BaseSegmentation(const Mat& edgeInput, int timingBlocks, int timingsPerBlock)
{
    cout << "Base Segmentation begin...\n";
    vector<long> timings;

    Mat output;

    for (int i = 0; i < timingBlocks; i++) {
        long blockTotalTime = 0;
        for (int j = 0; j < timingsPerBlock; j++) {
            auto algoStart = high_resolution_clock::now();

            Mat edges;

            // Ensure grayscale
            if (edgeInput.channels() == 3)
                cvtColor(edgeInput, edges, COLOR_BGR2GRAY);
            else
                edges = edgeInput.clone();

            int rows = edges.rows;
            int cols = edges.cols;

            //Keep only strong edges
            threshold(edges, edges, 40, 255, THRESH_BINARY);

            //Thicken edges to fully close petals
            Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(7, 7));
            dilate(edges, edges, kernel, Point(-1, -1), 2);

            //Create barrier image
            Mat barrier;
            bitwise_not(edges, barrier);

            //4. Flood - fill from border(background)
            Mat flood = barrier.clone();
            floodFill(flood, Point(0, 0), Scalar(0));

            //Enclosed regions = flower
            Mat flowerMask;
            bitwise_not(flood, flowerMask);

            //Clean small holes
            morphologyEx(flowerMask, flowerMask, MORPH_CLOSE,
                getStructuringElement(MORPH_ELLIPSE, Size(9, 9)));

            //Semantic Output
            Mat output(rows, cols, CV_8UC3, Scalar(0, 255, 0)); // background = green

            for (int y = 0; y < rows; y++)
            {
                const uchar* m = flowerMask.ptr<uchar>(y);
                Vec3b* out = output.ptr<Vec3b>(y);

                for (int x = 0; x < cols; x++)
                {
                    if (m[x] > 0)
                        out[x] = Vec3b(0, 0, 255); // flower = red
                }
            }

            auto algoEnd = high_resolution_clock::now();
            auto algoDuration = duration_cast<microseconds>(algoEnd - algoStart).count();
            blockTotalTime += algoDuration;
        }

        double blockAvg = blockTotalTime / (float)timingsPerBlock;
        timings.push_back(blockAvg);
        Helper::PrintCompletedBlock(i, timingsPerBlock, blockTotalTime);
    }

    Helper::SaveCSV(timings, "\\Segmentation\\BaseSegmentationTimings");
    Helper::PrintAverageAcrossBlocks(timings, timingBlocks);
    return output;
}

Mat OpenMPSegmentation(const Mat& edgeInput, int timingBlocks, int timingsPerBlock)
{
    cout << "OpenMP Segmentation begin...\n";
    vector<long> timings;

    Mat output;

    for (int i = 0; i < timingBlocks; i++) {
        long blockTotalTime = 0;
        for (int j = 0; j < timingsPerBlock; j++) {
            auto algoStart = high_resolution_clock::now();

            Mat edges;

            // Ensure grayscale
            if (edgeInput.channels() == 3)
                cvtColor(edgeInput, edges, COLOR_BGR2GRAY);
            else
                edges = edgeInput.clone();

            int rows = edges.rows;
            int cols = edges.cols;

            //Keep only strong edges
            threshold(edges, edges, 40, 255, THRESH_BINARY);

            //Thicken edges to fully close petals
            Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(7, 7));
            dilate(edges, edges, kernel, Point(-1, -1), 2);

            //Create barrier image
            Mat barrier;
            bitwise_not(edges, barrier);

            //4. Flood - fill from border(background)
            Mat flood = barrier.clone();
            floodFill(flood, Point(0, 0), Scalar(0));

            //Enclosed regions = flower
            Mat flowerMask;
            bitwise_not(flood, flowerMask);

            //Clean small holes
            morphologyEx(flowerMask, flowerMask, MORPH_CLOSE,
                getStructuringElement(MORPH_ELLIPSE, Size(9, 9)));

            //Semantic Output
            Mat output(rows, cols, CV_8UC3, Scalar(0, 255, 0)); // background = green

            #pragma omp parallel for
            for (int y = 0; y < rows; y++)
            {
                const uchar* m = flowerMask.ptr<uchar>(y);
                Vec3b* out = output.ptr<Vec3b>(y);

                for (int x = 0; x < cols; x++)
                {
                    if (m[x] > 0)
                        out[x] = Vec3b(0, 0, 255); // flower = red
                }
            }

            auto algoEnd = high_resolution_clock::now();
            auto algoDuration = duration_cast<microseconds>(algoEnd - algoStart).count();
            blockTotalTime += algoDuration;
        }

        double blockAvg = blockTotalTime / (float)timingsPerBlock;
        timings.push_back(blockAvg);
        Helper::PrintCompletedBlock(i, timingsPerBlock, blockTotalTime);
    }

    Helper::SaveCSV(timings, "\\Segmentation\\OpenMPSegmentationTimings");
    Helper::PrintAverageAcrossBlocks(timings, timingBlocks);
    return output;
}
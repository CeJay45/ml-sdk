using Newtonsoft.Json;
using System;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace TensorflowSDK.Services
{
    public class TfService
    {
        private readonly HttpClient _httpClient = new()
        {
            Timeout = TimeSpan.FromMilliseconds(Timeout.Infinite)
        };
        [Obsolete]
        public async Task<string> CreateModelAsync(string modelId, int[] layers, string activation, int inputShape)
        {
            var modelData = new ModelData
            {
                id = modelId,
                layers = layers,
                activation = activation,
                input_shape = inputShape
            };

            var response = await _httpClient.PostAsJsonAsync("http://127.0.0.1:5000/model", modelData);
            response.EnsureSuccessStatusCode();

            var result = await response.Content.ReadFromJsonAsync<ModelResponse>();
            return result.ModelId;
        }

        public async Task TrainModelAsync( int batchSize, int[] layers, string trainingFile)
        {
            var modelData = new ModelData
            {
                layers = layers
            };
            var response = await _httpClient.PostAsJsonAsync($"http://127.0.0.1:5000/train/{batchSize}/{trainingFile}", modelData);
            response.EnsureSuccessStatusCode();
        }

        public async Task AutoConfigModelAsync(string modelId, int batchSize, string trainingFile, int maxLayerSize, int maxLayerCount)
        {
            var response = await _httpClient.PostAsync($"http://127.0.0.1:5000/autoconfig/{modelId}/{batchSize}/{trainingFile}/{maxLayerSize}/{maxLayerCount}", null);
            response.EnsureSuccessStatusCode();
        }
        public async Task AutoConfigModelAsyncV2(string modelId, int batchSize, string trainingFile)
        {
            var response = await _httpClient.PostAsync($"http://127.0.0.1:5000/autoconfigV2/{modelId}/{batchSize}/{trainingFile}/{0}/{0}", null);
            response.EnsureSuccessStatusCode();
        }
        public async Task AutoConfigModelAsyncV3(string modelId, int batchSize, string trainingFile)
        {
            var response = await _httpClient.PostAsync($"http://127.0.0.1:5000/autoconfigV3/{modelId}/{batchSize}/{trainingFile}/{0}/{0}", null);
            response.EnsureSuccessStatusCode();
        }

        public async Task<string> PredictTextAsync(string text)
        {
            var content = new StringContent(JsonConvert.SerializeObject(new { text }), Encoding.UTF8, "application/json");
            HttpResponseMessage response = await _httpClient.PostAsync("http://127.0.0.1:5000/llm/predict", content);
            string responseBody = await response.Content.ReadAsStringAsync();
            return responseBody;
        }
        public async Task InitLLM()
        {
            HttpResponseMessage response = await _httpClient.PostAsync("http://127.0.0.1:5000/llm/init", null);
        }

        public async Task<double[][]> PredictAsync(string modelId, float[] inputData)
        {
            var response = await _httpClient.PostAsJsonAsync($"http://127.0.0.1:5000/predict/{modelId}", new { data = inputData });
            response.EnsureSuccessStatusCode();

            // Read the response as a string
            var jsonString = await response.Content.ReadAsStringAsync();

            // Deserialize the JSON string into the PredictionResponse class
            var predictionResponse = System.Text.Json.JsonSerializer.Deserialize<PredictionResponse>(jsonString);

            // Assuming you want the first set of predictions
            return predictionResponse.Predictions; // Return the first array of predictions
        }


        public async Task<string[]> GetAllModelIdsAsync()
        {
            var response = await _httpClient.GetAsync("http://127.0.0.1:5000/models");
            response.EnsureSuccessStatusCode();

            var result = await response.Content.ReadFromJsonAsync<ModelsResponse>();
            return result.Models;
        }
        
        public async Task Sha()
        {
            var d = await _httpClient.GetAsync("http://127.0.0.1:5000/sha");
        }

        public async Task<string> UploadFileAsync(string filePath)
        {
            using (var content = new MultipartFormDataContent())
            {
                var fileName = Path.GetFileName(filePath);
                using var fileStream = new FileStream(filePath, FileMode.Open, FileAccess.Read);

                content.Add(new StreamContent(fileStream), "file", fileName);

                var response = await _httpClient.PostAsync("http://127.0.0.1:5000/upload", content);
                response.EnsureSuccessStatusCode();

                return await response.Content.ReadAsStringAsync();
            }
        }

        private class ModelData
        {
            public string id { get; set; }
            public int[] layers { get; set; }
            public string activation { get; set; }
            public object input_shape { get; set; }
        }

        public class ModelResponse
        {
            public string ModelId { get; set; }
        }

        public class PredictionResponse
        {
            public double[][] Predictions { get; set; }
        }

        public class ModelsResponse
        {
            public string[] Models { get; set; }
        }
    }
}
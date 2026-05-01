use reqwest::{self, Client, RequestBuilder};
use serde::{Deserialize, Serialize};

pub struct HttpClient;

impl HttpClient {
    pub async fn get<T>(
        endpoint: &str,
        params: Option<&Vec<(String, String)>>,
        headers: Option<&Vec<(String, String)>>,
    ) -> Result<T, reqwest::Error>
    where
        T: for<'a> Deserialize<'a>,
    {
        let client = reqwest::Client::new();
        let request_builder = client.get(endpoint);
        HttpClient::execute(client, request_builder, params, headers, None::<()>).await
    }

    pub async fn post<T, B>(
        endpoint: &str,
        params: Option<&Vec<(String, String)>>,
        headers: Option<&Vec<(String, String)>>,
        body: Option<B>,
    ) -> Result<T, reqwest::Error>
    where
        T: for<'a> Deserialize<'a>,
        B: Serialize,
    {
        let client = reqwest::Client::new();
        let request_builder = client.post(endpoint);
        HttpClient::execute(client, request_builder, params, headers, body).await
    }

    pub async fn put<T, B>(
        endpoint: &str,
        params: Option<&Vec<(String, String)>>,
        headers: Option<&Vec<(String, String)>>,
        body: Option<B>,
    ) -> Result<T, reqwest::Error>
    where
        T: for<'a> Deserialize<'a>,
        B: Serialize,
    {
        let client = reqwest::Client::new();
        let request_builder = client.put(endpoint);
        HttpClient::execute(client, request_builder, params, headers, body).await
    }

    pub async fn patch<T, B>(
        endpoint: &str,
        params: Option<&Vec<(String, String)>>,
        headers: Option<&Vec<(String, String)>>,
        body: Option<B>,
    ) -> Result<T, reqwest::Error>
    where
        T: for<'a> Deserialize<'a>,
        B: Serialize,
    {
        let client = reqwest::Client::new();
        let request_builder = client.patch(endpoint);
        HttpClient::execute(client, request_builder, params, headers, body).await
    }

    pub async fn delete<T>(
        endpoint: &str,
        params: Option<&Vec<(String, String)>>,
        headers: Option<&Vec<(String, String)>>,
    ) -> Result<T, reqwest::Error>
    where
        T: for<'a> Deserialize<'a>,
    {
        let client = reqwest::Client::new();
        let request_builder = client.delete(endpoint);
        HttpClient::execute(client, request_builder, params, headers, None::<()>).await
    }

    pub async fn options<T>(
        endpoint: &str,
        params: Option<&Vec<(String, String)>>,
        headers: Option<&Vec<(String, String)>>,
    ) -> Result<T, reqwest::Error>
    where
        T: for<'a> Deserialize<'a>,
    {
        let client = reqwest::Client::new();
        let request_builder = client.request(reqwest::Method::OPTIONS, endpoint);
        HttpClient::execute(client, request_builder, params, headers, None::<()>).await
    }

    async fn execute<T, B>(
        client: Client,
        mut request_builder: RequestBuilder,
        params: Option<&Vec<(String, String)>>,
        headers: Option<&Vec<(String, String)>>,
        body: Option<B>,
    ) -> Result<T, reqwest::Error>
    where
        T: for<'a> Deserialize<'a>,
        B: Serialize,
    {
        if let Some(p) = params {
            request_builder = request_builder.query(p);
        }

        if let Some(h) = headers {
            for (key, value) in h {
                request_builder = request_builder.header(key, value);
            }
        }

        if let Some(b) = body {
            request_builder = request_builder.json(&b);
        }

        let request = request_builder.build()?;
        let response = client.execute(request).await?;
        let body = response.json::<T>().await?;
        Ok(body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Serialize;
    use derive_builder::Builder;
    use reqwest::StatusCode;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[derive(Debug, Builder, Serialize, Deserialize, PartialEq)]
    #[builder(setter(into))]
    struct TestResponse {
        amount: i32,
        names: Vec<String>,
    }

    #[derive(Debug, Builder, Serialize, Deserialize, PartialEq)]
    #[builder(setter(into))]
    struct TestError {
        code: u32,
        message: String,
    }

    fn mock_test_response() -> TestResponse {
        TestResponseBuilder::default()
            .amount(50)
            .names(vec!["abc".to_string(), "def".to_string()])
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn test_get_response() {
        let mock_server = MockServer::start().await;
        let mock_test_response = mock_test_response();

        Mock::given(method("GET"))
            .and(path("/testresponse"))
            .and(query_param("a", "b"))
            .and(query_param("c", "d"))
            .respond_with(ResponseTemplate::new(StatusCode::OK).set_body_json(&mock_test_response))
            .mount(&mock_server)
            .await;

        let endpoint = format!("{}/testresponse", mock_server.uri());
        let params = vec![
            ("a".to_string(), "b".to_string()),
            ("c".to_string(), "d".to_string()),
        ];
        let response: Result<TestResponse, reqwest::Error> =
            HttpClient::get(&endpoint, Some(&params), None).await;

        assert_eq!(response.unwrap(), mock_test_response);
    }

    #[tokio::test]
    async fn test_get_connection_refused() {
        let endpoint = "http://127.0.0.1:1"; // Port 1 is usually closed/refused

        let result: Result<TestResponse, reqwest::Error> =
            HttpClient::get(endpoint, None, None).await;

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.is_connect());
    }

    #[tokio::test]
    async fn test_post_response() {
        let mock_server = MockServer::start().await;
        let mock_test_response = mock_test_response();

        #[derive(Debug, Serialize, Deserialize, PartialEq)]
        struct TestRequest {
            data: String,
        }

        let test_request = TestRequest {
            data: "hello world".to_string(),
        };

        Mock::given(method("POST"))
            .and(path("/testpost"))
            .respond_with(ResponseTemplate::new(StatusCode::OK).set_body_json(&mock_test_response))
            .mount(&mock_server)
            .await;

        let endpoint = format!("{}/testpost", mock_server.uri());
        let response: Result<TestResponse, reqwest::Error> =
            HttpClient::post(&endpoint, None, None, Some(test_request)).await;

        assert_eq!(response.unwrap(), mock_test_response);
    }

    #[tokio::test]
    async fn test_put_response() {
        let mock_server = MockServer::start().await;
        let mock_test_response = mock_test_response();

        Mock::given(method("PUT"))
            .and(path("/testput"))
            .respond_with(ResponseTemplate::new(StatusCode::OK).set_body_json(&mock_test_response))
            .mount(&mock_server)
            .await;

        let endpoint = format!("{}/testput", mock_server.uri());
        let response: Result<TestResponse, reqwest::Error> =
            HttpClient::put(&endpoint, None, None, Some("body")).await;

        assert_eq!(response.unwrap(), mock_test_response);
    }

    #[tokio::test]
    async fn test_patch_response() {
        let mock_server = MockServer::start().await;
        let mock_test_response = mock_test_response();

        Mock::given(method("PATCH"))
            .and(path("/testpatch"))
            .respond_with(ResponseTemplate::new(StatusCode::OK).set_body_json(&mock_test_response))
            .mount(&mock_server)
            .await;

        let endpoint = format!("{}/testpatch", mock_server.uri());
        let response: Result<TestResponse, reqwest::Error> =
            HttpClient::patch(&endpoint, None, None, Some("body")).await;

        assert_eq!(response.unwrap(), mock_test_response);
    }

    #[tokio::test]
    async fn test_delete_response() {
        let mock_server = MockServer::start().await;
        let mock_test_response = mock_test_response();

        Mock::given(method("DELETE"))
            .and(path("/testdelete"))
            .respond_with(ResponseTemplate::new(StatusCode::OK).set_body_json(&mock_test_response))
            .mount(&mock_server)
            .await;

        let endpoint = format!("{}/testdelete", mock_server.uri());
        let response: Result<TestResponse, reqwest::Error> =
            HttpClient::delete(&endpoint, None, None).await;

        assert_eq!(response.unwrap(), mock_test_response);
    }

    #[tokio::test]
    async fn test_options_response() {
        let mock_server = MockServer::start().await;
        let mock_test_response = mock_test_response();

        Mock::given(method("OPTIONS"))
            .and(path("/testoptions"))
            .respond_with(ResponseTemplate::new(StatusCode::OK).set_body_json(&mock_test_response))
            .mount(&mock_server)
            .await;

        let endpoint = format!("{}/testoptions", mock_server.uri());
        let response: Result<TestResponse, reqwest::Error> =
            HttpClient::options(&endpoint, None, None).await;

        assert_eq!(response.unwrap(), mock_test_response);
    }
}

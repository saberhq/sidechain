{{ with .Page.Resources.GetMatch (.Get "src") }}![{{ $.Get "alt" }}]({{ .Permalink }}){{ with $.Get "caption" }}

{{ . }}{{ end }}{{ end }}

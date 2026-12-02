{{ with .Page.Resources.GetMatch (.Get "src") }}![{{ $.Get "alt" }}]({{ .Permalink }}){{ end }}
